---
id: FEAT-182
title: "[FEAT-182] Add kto_objective and an unpaired preference dataset"
labels: ["enhancement", "area: training", "area: data", "priority: P3", "roadmap: 2026-12-03"]
sources: ["PA Q12 P-PREF-LOSS F4", "PA Q5", "code/post_a/05_kto.py", "code/post_a/05_kto.out"]
depends_on: ["FEAT-181", "FEAT-185"]
related_issues: [888, 981]
status: READY
---

**Category:** Training · **Priority:** P3 · **Size:** L · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-182: NNx can only train on paired preferences `(prompt, chosen, rejected)`. Much real feedback is unpaired: one completion with a thumbs-up or thumbs-down. KTO trains on exactly that. This ticket adds `nnx.NNUnpairedPreferenceDataset(prompts, completions, labels, tokenizer, ...)`, which yields `(prompt_ids, completion_ids, labels)` batches with `torch.bool` labels. It also adds `nnx.kto_objective(ref_model, *, beta=0.1, desirable_weight=1.0, undesirable_weight=1.0, pad_token_id=None, prompt_packing=True, nonfinite="fail")`, an objective with TRL 1.19's KTO loss and KL reference point. Like `dpo_objective`, it supports gradient accumulation and bfloat16 and checkpoints its reference once per run. The DPO batch check now names `kto_objective` when it sees a KTO batch.

## Context

**What happens today.**
- The only preference dataset is `NNPreferenceDataset` (`src/nnx/nn/dataset/nn_preference_dataset.py` L84-L255), which requires a chosen and a rejected response for every prompt.
- The only preference trainers are `dpo_train_step_factory` and, after FEAT-181, `dpo_objective`. The roadmap study fed KTO rows to the factory and got a raw torch error from inside the forward (`code/post_a/05_kto.out` line 7):

  ```
  [refused] dpo_train_step_factory on (prompt, completion, label) rows: RuntimeError: Tensors must have same number of dimensions: got 2 and 1
  ```

  FIX-164 turns that into a `ValueError` naming the unpaired batch. Nothing in NNx can train it.

**Why it matters.** Thumbs-up/down logs, rated samples and filtered generations give one label per completion, not pairs. Turning them into pairs throws data away or invents comparisons. KTO uses each labelled completion directly; its paper reports that it matches or exceeds DPO at scales from 1B to 30B parameters.

**History.**
- The roadmap study implemented KTO on NNx's objective engine (`code/post_a/05_kto.py`). It matched its own reference implementation of TRL's loss with a difference of 0.0 and raised validation `p_correct` from 0.315 to 0.724 in 3 epochs, the same as its raw loop. It trained with accumulation and bfloat16 (`05_kto.out` lines 8-11).
- The study's notes (`nnx_mapping_posttraining_a.md` Q12, P-PREF-LOSS F4) propose a new `src/nnx/paradigms/kto.py` with `kto_objective(ref_model, *, beta=0.1, desirable_weight=1.0, undesirable_weight=1.0, pad_token_id=None)` and `NNUnpairedPreferenceDataset` in `src/nnx/nn/dataset/`, "z0 from rolled pairs, detached and clamped ≥ 0, per microbatch". They refuse non-bool labels and `B < 2`, and "warn when `w_d·n_d/(w_u·n_u) ∉ [1, 4/3]`".
- This ticket follows the notes, with these choices:
  - The module is `src/nnx/paradigms/kto_objective.py`, as `dpo_objective.py` (FEAT-181) and `jepa_objective.py` are.
  - `prompt_packing` and `nonfinite` are added, with `dpo_objective`'s meaning.
  - The dataset sits in `nn_preference_dataset.py` beside `NNPreferenceDataset` and shares its tokenizer-size helper.
  - There is no weight-ratio warning. The objective only sees microbatches, so it cannot count the labels. The dataset exposes `n_desirable` and `n_undesirable` instead, and the docs give the rule.
  - The dataset refuses a train batching that leaves a one-row batch, so the `B < 2` refusal cannot fire mid-epoch on a loader it built.
- FIX-164's refusal says a 1-D third entry "is an unpaired (prompt, completion, label) batch, which DPO cannot train". This ticket appends "; train it with kto_objective" to that message. FIX-164's test matches a prefix, so it still passes.
- #888 (FIX-131) landed on develop in #1164 (`a237f15`): it documents the DPO refusals in `docs/dpo.md` §1 and §3 and the factory's `Raises:`; this ticket adds a new `docs/dpo.md` section and edits none of #888's places. #981 (FEAT-132, open) keeps the signatures of `_require_response_tokens` and `_require_prompt_tokens`, which this objective calls.

**Background for the worker.**
- **KTO** (Ethayarajh et al., "KTO: Model Alignment as Prospect Theoretic Optimization", 2024, arXiv 2402.01306) scores a completion by its implied reward `r = P - R`, the policy's minus the frozen reference's summed log-probability of the completion. It compares `r` with a reference point `z0`, an estimate of the KL divergence between policy and reference. A desirable completion is pushed above `z0`, an undesirable one below it. With `b = beta` and `σ` the logistic sigmoid, each row's loss is `desirable_weight · (1 - σ(b·(r - z0)))` or `undesirable_weight · (1 - σ(b·(z0 - r)))`, averaged over the rows. Eq. 8 of the paper recommends `desirable_weight · n_desirable / (undesirable_weight · n_undesirable)` in `[1, 4/3]`.
- **The KL reference point in TRL 1.19** (`huggingface/trl`, tag `v1.19.0`, `trl/trainer/kto_trainer.py`):
  - each completion is rotated by one inside each batch: `KL_completion_ids = [completion_ids[-1]] + completion_ids[:-1]` (L1239-L1240), so row `i`'s prompt meets row `i-1`'s completion;
  - `kl = (KL_logps - ref_KL_logps).mean().detach()`, then averaged across processes and `.clamp(min=0)` (L1532-L1533);
  - the losses are `1 - F.sigmoid(self.beta * (chosen_logratios - kl))` (L1542) and `1 - F.sigmoid(self.beta * (kl - rejected_logratios))` (L1559), weighted (L1569) and averaged with `nanmean` (L1637);
  - TRL refuses a per-device batch of 1 (L933-L935), because the rotated pair would be the row itself.
  - TRL rotates at dataset preparation and therefore requires sequential sampling. This ticket rotates inside each microbatch with `torch.roll`, which gives the same pairs for a sequential loader and also works for a shuffled one.
- **Objectives**, `_own_precision`, `pinned_eval`, `_response_logprobs`, the validators and `FrozenModel` work as described in FEAT-181's background. `LossTerm("kto", losses.sum(), rows)` lets the engine average over the window's rows, so accumulation is exact.
- **Datasets.** `NNDatasetBase` subclasses are frozen `kw_only` dataclasses that set `name`, `batch_sizes`, `train_loader`, `val_loader`, `test_loader`, `input_dim`, `output_dim` and `_state` in `__post_init__` through `object.__setattr__`. `require_batch_sizes(value, *, owner)` (`src/nnx/_validation.py` L197) validates the `(train, val, test)` tuple; `None` means one batch holding the whole split. `random_split` with a seeded `torch.Generator` makes the split reproducible.
- **Labels.** A Python `bool` or a `numpy.bool_` is accepted (`numpy>=1.24` is a core dependency); an `int` is refused, because `1`/`0` labels are easy to mistake for class ids.
- **Torch floor** is `torch>=2.4`. `torch.roll`, `torch.where` and `Tensor.clamp(min=...)` exist there.

**Proposal.**
1. Create `src/nnx/paradigms/kto_objective.py`:

   ```python
   """KTO (Kahneman-Tversky Optimization) as an objective.

   KTO trains on **unpaired** binary feedback: each row is one completion
   labelled desirable or undesirable, with no paired alternative, as
   :class:`nnx.NNUnpairedPreferenceDataset` yields it::

       reference = copy.deepcopy(policy)  # before training
       data = NNUnpairedPreferenceDataset(prompts=..., completions=..., labels=..., tokenizer=..., pad_token_id=pad)
       policy.train(params=NNTrainParams(train_loader=data.train_loader, ...), objective=kto_objective(reference, pad_token_id=pad))

   Per row, with ``r = log π(y|x) − log π_ref(y|x)`` (summed completion
   log-probabilities) and ``β = beta``, the loss is

   ::

       desirable:    desirable_weight   · (1 − σ(β · (r − z0)))
       undesirable:  undesirable_weight · (1 − σ(β · (z0 − r)))

   averaged over the rows. ``z0`` is the batch's KL reference point, as in
   TRL 1.19's ``KTOTrainer``: each prompt is paired with the completion of
   the previous row (the batch's completions rolled by one), and
   ``z0 = max(0, mean(log π(y'|x) − log π_ref(y'|x)))`` over those
   mismatched pairs, with no gradient. It is estimated per microbatch, as
   TRL estimates it per device batch.
   """

   from __future__ import annotations

   from collections.abc import Mapping, Sequence
   from typing import Any, Optional

   import torch

   from .._step_helpers import pinned_eval
   from .._validation import require_count, require_finite_real, shown
   from ..nn.nn_model import NNModel
   from ..nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
   from ..objectives import LossTerm, Objective, ObjectiveContext, ObjectiveResult, _own_precision
   from ..reference_models import FrozenModel, freeze_reference
   from .dpo import _described, _require_prompt_tokens, _require_response_tokens, _response_logprobs

   __all__ = ["KTOObjective", "kto_objective"]

   _TERM = "kto"


   def _unpack_unpaired_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
       """``(prompt_ids, completion_ids, labels)``, refused unless the ids are
       2-D ``torch.long`` tensors, the labels a 1-D ``torch.bool`` tensor, all
       with the same number of rows, at least 2."""
       if not (isinstance(batch, (list, tuple)) and len(batch) == 3):
           raise ValueError(
               "KTO step expects (prompt_ids, completion_ids, labels) — got "
               f"{type(batch).__name__} of length {len(batch) if hasattr(batch, '__len__') else '?'}"
           )
       prompt_ids, completion_ids, labels = batch
       for name, ids in (("prompt_ids", prompt_ids), ("completion_ids", completion_ids)):
           if not torch.is_tensor(ids) or ids.ndim != 2 or ids.dtype != torch.long:
               raise ValueError(
                   "KTO step expects (prompt_ids, completion_ids, labels): the ids 2-D torch.long tensors and the "
                   f"labels a 1-D torch.bool tensor; {name} is {_described(ids)}"
               )
       if not torch.is_tensor(labels) or labels.ndim != 1 or labels.dtype != torch.bool:
           paired = (
               "; a 2-D third entry is a paired (prompt, chosen, rejected) batch: train it with dpo_objective"
               if torch.is_tensor(labels) and labels.ndim == 2
               else ""
           )
           raise ValueError(
               "KTO step expects (prompt_ids, completion_ids, labels): the ids 2-D torch.long tensors and the "
               f"labels a 1-D torch.bool tensor; labels is {_described(labels)}{paired}"
           )
       rows = (prompt_ids.shape[0], completion_ids.shape[0], labels.shape[0])
       if len(set(rows)) != 1:
           raise ValueError(
               "KTO step expects the same number of rows in prompt_ids, completion_ids and labels; got "
               f"{rows[0]}, {rows[1]} and {rows[2]}"
           )
       if rows[0] < 2:
           raise ValueError(
               f"kto_objective needs at least 2 rows per microbatch, got {rows[0]}: the KL reference point pairs "
               "each prompt with another row's completion"
           )
       return prompt_ids, completion_ids, labels


   class KTOObjective(Objective):
       """KTO as an objective (see :func:`kto_objective`)."""

       def __init__(
           self,
           ref_model: NNModel,
           *,
           beta: float = 0.1,
           desirable_weight: float = 1.0,
           undesirable_weight: float = 1.0,
           pad_token_id: Optional[int] = None,
           prompt_packing: bool = True,
           nonfinite: str = "fail",
       ) -> None:
           super().__init__(nonfinite=nonfinite)
           owner = "kto_objective"
           if not isinstance(getattr(ref_model, "net", None), torch.nn.Module):
               raise TypeError(
                   f"kto_objective needs an NNModel reference (a model with a net), got {type(ref_model).__name__}"
               )
           self.beta = require_finite_real(
               beta,
               "beta",
               owner=owner,
               minimum=0,
               exclusive_min=True,
               domain_message=f"beta must be a finite positive number, got {shown(beta, real=True)}",
           )
           weights = []
           for name, value in (("desirable_weight", desirable_weight), ("undesirable_weight", undesirable_weight)):
               weights.append(
                   require_finite_real(
                       value,
                       name,
                       owner=owner,
                       minimum=0,
                       exclusive_min=True,
                       domain_message=f"{name} must be a finite positive number, got {shown(value, real=True)}",
                   )
               )
           self.desirable_weight, self.undesirable_weight = weights
           if pad_token_id is not None:
               pad_token_id = require_count(pad_token_id, "pad_token_id", owner=owner, minimum=0)
           if not isinstance(prompt_packing, bool):
               raise ValueError(
                   f"kto_objective requires prompt_packing to be a bool, got {shown(prompt_packing)} of type "
                   f"{type(prompt_packing).__name__}"
               )
           self.pad_token_id = pad_token_id
           self.prompt_packing = prompt_packing
           self.ref_model = ref_model
           # The reference's weights are checkpointed once per run (FEAT-185).
           self.reference = FrozenModel(ref_model, name="kto.reference")
           self.__nnx_components__ = (self.reference,)

       def spec(self) -> dict[str, Any]:
           """The hyperparameters that define the loss (FIX-161's run-id spec):
           ``beta`` always, the others only when not at their default."""
           spec: dict[str, Any] = {"beta": self.beta}
           if self.desirable_weight != 1.0:
               spec["desirable_weight"] = self.desirable_weight
           if self.undesirable_weight != 1.0:
               spec["undesirable_weight"] = self.undesirable_weight
           if self.pad_token_id is not None:
               spec["pad_token_id"] = self.pad_token_id
           if not self.prompt_packing:
               spec["prompt_packing"] = False
           return spec

       def check_run(
           self, model: NNModel, *, optimizers: Mapping[str, torch.optim.Optimizer], callbacks: Sequence[Any]
       ) -> None:
           """Refuse, before any run is reserved or anything is frozen, a
           reference that is the policy's net, lies inside it or shares a
           parameter with it; then freeze the reference."""
           freeze_reference(self.ref_model, policy=model)

       def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:
           model, ref = ctx.model, self.ref_model
           pad, packing = self.pad_token_id, self.prompt_packing
           prompt_ids, completion_ids, labels = _unpack_unpaired_batch(ctx.batch)
           prompt_ids, completion_ids, labels = (t.to(model.device) for t in (prompt_ids, completion_ids, labels))
           _require_response_tokens(completion_ids, pad, "completion")
           if packing:
               _require_prompt_tokens(prompt_ids, pad)
           rows = prompt_ids.shape[0]
           # Mismatched pairs for the KL reference point: row i's prompt with row i-1's completion.
           kl_completion_ids = completion_ids.roll(1, dims=0)

           model.net.train()
           policy = _response_logprobs(model.net, prompt_ids, completion_ids, pad_token_id=pad, prompt_packing=packing)
           with torch.no_grad():
               policy_kl = _response_logprobs(
                   model.net, prompt_ids, kl_completion_ids, pad_token_id=pad, prompt_packing=packing
               )
               with pinned_eval(ref.net), _own_precision(ctx, ref):
                   both = _response_logprobs(
                       ref.net,
                       torch.cat([prompt_ids, prompt_ids]).to(ref.device),
                       torch.cat([completion_ids, kl_completion_ids]).to(ref.device),
                       pad_token_id=pad,
                       prompt_packing=packing,
                   ).to(model.device)
           reference, reference_kl = both[:rows], both[rows:]
           z0 = (policy_kl - reference_kl).mean().clamp(min=0)
           log_ratio = policy - reference
           losses = torch.where(
               labels,
               self.desirable_weight * (1 - torch.sigmoid(self.beta * (log_ratio - z0))),
               self.undesirable_weight * (1 - torch.sigmoid(self.beta * (z0 - log_ratio))),
           )
           term = LossTerm(_TERM, losses.sum(), rows)

           rewards = self.beta * log_ratio.detach()
           extra = {"kl": float(z0)}
           if bool(labels.any()):
               extra["reward_desirable"] = float(rewards[labels].mean())
           if not bool(labels.all()):
               extra["reward_undesirable"] = float(rewards[~labels].mean())
           return ObjectiveResult((term,), NNEvaluationDataPoint(extra=extra))


   def kto_objective(
       ref_model: NNModel,
       *,
       beta: float = 0.1,
       desirable_weight: float = 1.0,
       undesirable_weight: float = 1.0,
       pad_token_id: Optional[int] = None,
       prompt_packing: bool = True,
       nonfinite: str = "fail",
   ) -> KTOObjective:
       """KTO (Kahneman-Tversky Optimization) on unpaired desirable / undesirable completions, as an objective.

       Args:
           ref_model: the frozen reference policy, a model kept apart from the
               policy (``copy.deepcopy(policy)`` before training). Frozen by
               ``check_run`` and checkpointed once per run as the component
               ``"kto.reference"``.
           beta: the inverse temperature ``β`` (> 0).
           desirable_weight: ``λ_D`` (> 0), the weight of a desirable row.
           undesirable_weight: ``λ_U`` (> 0), the weight of an undesirable
               row. TRL recommends ``desirable_weight · n_desirable /
               (undesirable_weight · n_undesirable)`` in ``[1, 4/3]``
               (``NNUnpairedPreferenceDataset`` counts both).
           pad_token_id: the padding id of the batches; ``None`` when nothing
               is padded.
           prompt_packing: the response layout, as in
               :func:`~nnx.paradigms.dpo_train_step_factory`.
           nonfinite: the update engine's policy for a non-finite loss or
               gradient (``"fail"`` or ``"skip"``).

       Returns:
           A :class:`KTOObjective` returning the loss term ``"kto"``
           (normalised by the number of rows) and a record with ``kl`` (the
           batch's ``z0``), ``reward_desirable`` and ``reward_undesirable``
           (the mean ``β · r`` of each label present in the microbatch).

       Raises:
           TypeError: if ``ref_model`` has no ``net`` module.
           ValueError: if ``beta``, ``desirable_weight``,
               ``undesirable_weight``, ``pad_token_id`` or ``prompt_packing``
               is outside its domain.
       """
       return KTOObjective(
           ref_model,
           beta=beta,
           desirable_weight=desirable_weight,
           undesirable_weight=undesirable_weight,
           pad_token_id=pad_token_id,
           prompt_packing=prompt_packing,
           nonfinite=nonfinite,
       )
   ```

   Notes on the code:
   - `_unpack_unpaired_batch` runs before any forward. Its messages for the four malformed batches of the tests are fixed by the code; a paired batch (a 2-D third entry) gets a hint to use `dpo_objective`.
   - The policy's KL forward runs under `torch.no_grad()`, because `z0` carries no gradient (TRL detaches it). The reference scores the matched and the rotated completions in one forward over `2B` rows.
   - The record has no `loss` or `error`; the engine fills `loss` from the term. `reward_desirable` and `reward_undesirable` are present only when the microbatch holds that label.
2. `src/nnx/nn/dataset/nn_preference_dataset.py`:
   1. After `from typing import Optional, cast` (L22) add `import numpy as np` in the third-party group, before `import torch`.
   2. Between `_PreferenceCorpus` (ends L73) and `_pad_or_truncate` (L76) add:

      ```python
      def _tokenizer_vocab(tokenizer: object) -> Optional[int]:
          """The tokenizer's vocabulary size, added tokens included, or ``None``
          when it does not tell."""
          # len() counts added tokens (a Hugging Face tokenizer's vocab_size does not).
          vocab = len(cast(Sized, tokenizer)) if callable(getattr(type(tokenizer), "__len__", None)) else None
          if vocab is None:
              vocab = getattr(tokenizer, "vocab_size", None)
          if vocab is None and callable(getattr(tokenizer, "get_vocab_size", None)):  # a raw tokenizers.Tokenizer
              vocab = tokenizer.get_vocab_size()  # type: ignore[attr-defined]
          return None if vocab is None else int(vocab)
      ```
   3. In `NNPreferenceDataset.__post_init__`, replace the six lines from `        # len() counts added tokens (a Hugging Face tokenizer's vocab_size does not).` through `            vocab = self.tokenizer.get_vocab_size()  # type: ignore[attr-defined]` (L163-L168) with:

      ```python
              vocab = _tokenizer_vocab(self.tokenizer)
      ```

      The rest of the method is unchanged; its `int(vocab)` calls stay correct for an `int`.
   4. Append at the end of the file:

      ```python
      class _UnpairedCorpus(Dataset):
          """Internal ``Dataset`` over encoded ``(prompt, completion, label)`` rows."""

          def __init__(
              self,
              prompt_ids: list[list[int]],
              completion_ids: list[list[int]],
              labels: list[bool],
              max_prompt_len: int,
              max_completion_len: int,
              pad_token_id: int,
          ):
              self._prompt = torch.stack([_pad_or_truncate(p, max_prompt_len, pad_token_id) for p in prompt_ids])
              self._completion = torch.stack([_pad_or_truncate(c, max_completion_len, pad_token_id) for c in completion_ids])
              self._label = torch.tensor(labels, dtype=torch.bool)

          def __len__(self) -> int:
              return self._prompt.shape[0]

          def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
              return self._prompt[idx], self._completion[idx], self._label[idx]


      @dataclass(frozen=True, kw_only=True, slots=True)
      class NNUnpairedPreferenceDataset(NNDatasetBase):
          """Wrap parallel lists of (prompt, completion, label) rows as KTO loaders.

          Unpaired binary feedback: each completion is labelled desirable
          (``True``) or undesirable (``False``) on its own, with no paired
          alternative. Tokenizes every row through ``tokenizer.encode`` once,
          pads/truncates to fixed lengths (right side, with ``pad_token_id``)
          and splits into train / val / test ``DataLoader``s, as
          :class:`NNPreferenceDataset` does. Each batch is
          ``(prompt_ids, completion_ids, labels)``: ``(B, max_prompt_len)`` and
          ``(B, max_completion_len)`` ``torch.long`` tensors and a ``(B,)``
          ``torch.bool`` tensor, the shape :func:`nnx.paradigms.kto_objective`
          trains on.

          ``kto_objective`` pairs each row with another row's completion of the
          same batch, so a training batch of one row cannot train: a train
          batching that leaves one is refused. ``n_desirable`` /
          ``n_undesirable`` count the training split's labels, for choosing
          ``kto_objective``'s ``desirable_weight`` / ``undesirable_weight``.

          The other fields are :class:`NNPreferenceDataset`'s, with
          ``max_completion_len`` for its ``max_response_len``.
          """

          prompts: list[str]
          completions: list[str]
          labels: list[bool]
          tokenizer: object  # NNTokenizerParams — typed `object` to keep the lm extra optional

          max_prompt_len: int = 64
          max_completion_len: int = 64
          pad_token_id: int = 0

          batch_sizes: tuple[Optional[int], Optional[int], Optional[int]] = (None, None, None)
          val_proportion: float = 0.1
          test_proportion: float = 0.1
          name_override: Optional[str] = None
          seed: Optional[int] = field(default=None)

          n_desirable: int = field(init=False)
          n_undesirable: int = field(init=False)

          def __post_init__(self):
              owner = "NNUnpairedPreferenceDataset"
              for name, minimum in (("max_prompt_len", 1), ("max_completion_len", 1), ("pad_token_id", 0)):
                  object.__setattr__(self, name, require_count(getattr(self, name), name, owner=owner, minimum=minimum))
              if self.seed is not None:
                  object.__setattr__(
                      self, "seed", require_count(self.seed, "seed", owner=owner, minimum=0, maximum=2**32 - 1)
                  )
              if not 0.0 <= self.val_proportion < 1.0:
                  raise ValueError(f"val_proportion must be in [0, 1), got {self.val_proportion}")
              if not 0.0 <= self.test_proportion < 1.0:
                  raise ValueError(f"test_proportion must be in [0, 1), got {self.test_proportion}")
              if self.val_proportion + self.test_proportion >= 1.0:
                  raise ValueError(
                      f"val_proportion + test_proportion must be < 1, got {self.val_proportion + self.test_proportion}"
                  )
              if not (len(self.prompts) == len(self.completions) == len(self.labels)):
                  raise ValueError(
                      f"{owner}: prompts, completions, labels must align — got "
                      f"{len(self.prompts)} / {len(self.completions)} / {len(self.labels)}"
                  )
              if len(self.prompts) == 0:
                  raise ValueError(f"{owner} requires non-empty input lists")
              for index, label in enumerate(self.labels):
                  if not isinstance(label, (bool, np.bool_)):
                      raise ValueError(
                          f"{owner} labels must be bools (True = desirable), got {label!r} of type "
                          f"{type(label).__name__} at index {index}"
                      )
              requested = require_batch_sizes(self.batch_sizes, owner=owner)
              vocab = _tokenizer_vocab(self.tokenizer)
              if vocab is not None and self.pad_token_id >= vocab:
                  raise ValueError(f"{owner} pad_token_id={self.pad_token_id} is outside the vocabulary ({vocab})")

              n_total = len(self.prompts)
              n_val = int(n_total * self.val_proportion)
              n_test = int(n_total * self.test_proportion)
              n_train = n_total - n_val - n_test
              if n_train <= 0:
                  raise ValueError(
                      f"{owner}: not enough rows ({n_total}) for the requested "
                      f"val/test split ({self.val_proportion}, {self.test_proportion})"
                  )
              train_batch_size = n_train if requested[0] is None else requested[0]
              if n_train == 1 or train_batch_size == 1 or n_train % train_batch_size == 1:
                  raise ValueError(
                      f"{owner}: the training split of {n_train} rows in batches of {train_batch_size} leaves a batch "
                      "of one row, which kto_objective cannot train (each row's KL reference pairs it with another "
                      "row's completion): choose a train batch size that leaves no one-row batch"
                  )

              encode = self.tokenizer.encode  # type: ignore[attr-defined]
              full = _UnpairedCorpus(
                  prompt_ids=[encode(p) for p in self.prompts],
                  completion_ids=[encode(c) for c in self.completions],
                  labels=[bool(label) for label in self.labels],
                  max_prompt_len=self.max_prompt_len,
                  max_completion_len=self.max_completion_len,
                  pad_token_id=self.pad_token_id,
              )
              gen = torch.Generator().manual_seed(int(self.seed)) if self.seed is not None else torch.default_generator
              train_ds, val_ds, test_ds = random_split(full, [n_train, n_val, n_test], generator=gen)

              object.__setattr__(self, "name", self.name_override or owner)
              val_batch_size = max(1, n_val) if requested[1] is None else requested[1]
              test_batch_size = max(1, n_test) if requested[2] is None else requested[2]
              object.__setattr__(self, "batch_sizes", (train_batch_size, val_batch_size, test_batch_size))
              object.__setattr__(self, "train_loader", DataLoader(train_ds, batch_size=train_batch_size, shuffle=True))
              object.__setattr__(
                  self, "val_loader", DataLoader(val_ds, batch_size=val_batch_size, shuffle=False) if n_val > 0 else None
              )
              object.__setattr__(
                  self,
                  "test_loader",
                  DataLoader(test_ds, batch_size=test_batch_size, shuffle=False) if n_test > 0 else None,
              )
              n_desirable = int(full._label[list(train_ds.indices)].sum())
              object.__setattr__(self, "n_desirable", n_desirable)
              object.__setattr__(self, "n_undesirable", n_train - n_desirable)

              vocab_size = vocab if vocab is not None else int(self.tokenizer.vocab_size)  # type: ignore[attr-defined]
              object.__setattr__(self, "input_dim", vocab_size)
              object.__setattr__(self, "output_dim", vocab_size)
              object.__setattr__(
                  self,
                  "_state",
                  dict(
                      name=self.name,
                      vocab_size=vocab_size,
                      n_train=n_train,
                      n_val=n_val,
                      n_test=n_test,
                      max_prompt_len=self.max_prompt_len,
                      max_completion_len=self.max_completion_len,
                      pad_token_id=self.pad_token_id,
                  ),
              )
      ```

      The validation follows `NNPreferenceDataset` line for line (counts, seed, proportions, alignment, non-empty input, batch sizes, pad id against the vocabulary), all before `tokenizer.encode` runs. Two checks are new: every label must be a `bool` or `numpy.bool_`, and the train batching must not leave a one-row batch. `n_desirable` and `n_undesirable` count the training split only.
3. `src/nnx/paradigms/dpo.py`, in `_unpack_preference_batch` (as FIX-164 leaves it): change the hint's second string from `"every row needs a chosen and a rejected response"` to `"every row needs a chosen and a rejected response; train it with kto_objective"`.
4. Exports (after FEAT-181's edits to the same lines):
   1. `src/nnx/paradigms/__init__.py`:
      - after `from .jepa_objective import JEPAObjective, jepa_objective` add `from .kto_objective import KTOObjective, kto_objective`;
      - in `__all__`, after `"DPO_LOSS_TYPES",` add `"KTOObjective",` and `"kto_objective",`;
      - in the module docstring, after the `dpo_objective` bullet, add:

        ```
          - :func:`kto_objective` / :class:`KTOObjective` — KTO on unpaired
            desirable / undesirable completions
            (:class:`nnx.NNUnpairedPreferenceDataset`), as an objective.
        ```
   2. `src/nnx/__init__.py`:
      - change `from .nn.dataset.nn_preference_dataset import NNPreferenceDataset` (L141) to `from .nn.dataset.nn_preference_dataset import NNPreferenceDataset, NNUnpairedPreferenceDataset`;
      - in the `from .paradigms import (...)` block add `KTOObjective,` after `JEPATrainStep,` and `kto_objective,` after `kd_train_step_factory,`;
      - in `__all__` add `"NNUnpairedPreferenceDataset",` after `"NNPreferenceDataset",` (L445), and `"KTOObjective",` and `"kto_objective",` after FEAT-181's `"DPO_LOSS_TYPES",`.

   `tests/test_public_api_exports.py` checks exports by subset, so it needs no change.
5. `scripts/docs/api_reference_catalog.txt`:
   1. §5.1: after `@api nnx.nn.dataset.nn_preference_dataset.NNPreferenceDataset` (L793) add a blank line and `@api nnx.nn.dataset.nn_preference_dataset.NNUnpairedPreferenceDataset`.
   2. §14.6: after FEAT-181's `@api nnx.paradigms.dpo_objective.DPOObjective` add, each entry separated by a blank line:

      ```
      @api nnx.paradigms.kto_objective members=

      @api nnx.paradigms.kto_objective.kto_objective

      @api nnx.paradigms.kto_objective.KTOObjective
      ```

   Then run `uv run python -m scripts.docs.build_api_reference`.
6. `docs/dpo.md`: append this section at the end of the file, after FEAT-181's §9:

   ````
   ## 10. Unpaired feedback: `kto_objective`

   KTO (Ethayarajh et al., 2024) trains on completions labelled desirable or
   undesirable one at a time, with no paired alternative.
   `nnx.NNUnpairedPreferenceDataset` yields `(prompt_ids, completion_ids, labels)`
   batches, with `labels` a `torch.bool` tensor (`True` = desirable), and
   `nnx.kto_objective` trains on them:

   ```python
   import copy
   from nnx import NNOptimParams, NNTrainParams, NNUnpairedPreferenceDataset, Optims, kto_objective

   feedback = NNUnpairedPreferenceDataset(
       prompts=["...", "..."],
       completions=["...", "..."],
       labels=[True, False],
       tokenizer=tokenizer,
       max_prompt_len=64,
       max_completion_len=64,
       pad_token_id=1,  # "<pad>"
       batch_sizes=(8, 8, 8),
       seed=0,
   )
   ref_model = copy.deepcopy(policy)  # before training
   policy.train(
       params=NNTrainParams(
           n_epochs=5,
           train_loader=feedback.train_loader,
           optim=NNOptimParams(name=Optims.ADAM, max_lr=5e-5,
                               momentum=(0.9, 0.999), weight_decay=0.0),
       ),
       objective=kto_objective(
           ref_model,
           beta=0.1,
           undesirable_weight=feedback.n_desirable / feedback.n_undesirable,
           pad_token_id=1,
       ),
   )
   ```

   With `r = P - R` (the policy's minus the reference's summed log-probability
   of the completion), `b = beta` and `σ` the logistic sigmoid, each row's loss
   is `desirable_weight · (1 - σ(b·(r - z0)))` for a desirable completion and
   `undesirable_weight · (1 - σ(b·(z0 - r)))` for an undesirable one, averaged
   over the rows. `z0` is the batch's KL reference point, as in TRL 1.19's
   `KTOTrainer`: each prompt is paired with the previous row's completion, and
   `z0 = max(0, mean(P' - R'))` over those mismatched pairs, with no gradient.

   - `z0` is estimated per microbatch, so every training batch needs at least
     2 rows. The dataset refuses a train batch size that leaves a batch of
     one row, and the objective refuses a one-row microbatch.
   - TRL builds the mismatched pairs once, when it prepares the dataset, and
     requires sequential sampling. Here they are built inside each
     microbatch, so a shuffled loader works.
   - Weights: the KTO paper recommends
     `desirable_weight · n_desirable / (undesirable_weight · n_undesirable)`
     in `[1, 4/3]`. `feedback.n_desirable` and `feedback.n_undesirable` count
     the training split.
   - The record carries `kl` (the batch's `z0`), and `reward_desirable` /
     `reward_undesirable`: the mean `b·r` of each label present in the
     microbatch.
   - Gradient accumulation and mixed precision work as for `dpo_objective`
     (§9). The reference is frozen when training starts and checkpointed
     once per run as the component `"kto.reference"`.
   - A KTO batch passed to `dpo_train_step_factory` or `dpo_objective` is
     refused before any forward, with a message that names `kto_objective`.
   ````
7. `CHANGELOG.md`, `## [Unreleased]` → `### Added` (L65): add at the end of the list, after FEAT-181's bullet:

   ```
   - **KTO trains on unpaired feedback.** `nnx.NNUnpairedPreferenceDataset(prompts=, completions=, labels=, tokenizer=, ...)` yields `(prompt_ids, completion_ids, labels)` batches with `torch.bool` labels (`True` = desirable) and counts each label in the training split. `nnx.kto_objective(ref_model, *, beta=0.1, desirable_weight=1.0, undesirable_weight=1.0, pad_token_id=None, prompt_packing=True, nonfinite="fail")` trains them with TRL's KTO loss and per-batch KL reference point; gradient accumulation and mixed precision work, and the reference is checkpointed once per run as `"kto.reference"`. The DPO batch check now names `kto_objective` when it is given a KTO batch.
   ```
8. Create `tests/test_paradigms_kto.py`. It imports the DPO tests' `_make_tokenizer` and `_make_model` (pad id 1):

   ```python
   """FEAT-182: KTO on unpaired desirable / undesirable completions."""

   from __future__ import annotations

   import copy
   import os

   import numpy as np
   import pytest
   import torch

   pytest.importorskip("tokenizers")

   from nnx import (  # noqa: E402
       Devices,
       GenerativeNNModel,
       Losses,
       Nets,
       NNModelParams,
       NNOptimParams,
       NNTrainParams,
       NNUnpairedPreferenceDataset,
       Optims,
       PrecisionPolicy,
       kto_objective,
       set_seed,
   )
   from nnx.objectives import ObjectiveContext  # noqa: E402
   from nnx.paradigms.dpo import _response_logprobs  # noqa: E402
   from tests.test_paradigms_dpo import _make_model, _make_tokenizer  # noqa: E402

   _PROMPTS = ["the cat", "the dog", "the world", "hello there", "good morning", "the cat", "the dog", "the world"]
   _COMPLETIONS = ["is happy", "is loud", "is round", "friend", "sunshine", "sat on the mat", "ran", "is full of pain"]
   _LABELS = [True, False, True, True, True, False, False, False]


   def _dataset(tokenizer, **changes):
       arguments = dict(
           prompts=_PROMPTS,
           completions=_COMPLETIONS,
           labels=_LABELS,
           tokenizer=tokenizer,
           max_prompt_len=8,
           max_completion_len=8,
           pad_token_id=1,
           batch_sizes=(4, None, None),
           val_proportion=0.0,
           test_proportion=0.0,
           seed=0,
       )
       return NNUnpairedPreferenceDataset(**(arguments | changes))


   def _fit(policy, loader, objective, *, accumulate=1):
       return policy.train(
           params=NNTrainParams(
               n_epochs=2,
               seed=0,
               overwrite_existing=True,
               train_loader=loader,
               optim=NNOptimParams(
                   name=Optims.SGD, max_lr=0.05, momentum=0.0, weight_decay=0.0, accumulate_grad_batches=accumulate
               ),
           ),
           objective=objective,
       )


   def _c02_kto_loss(logp, ref_logp, desirable, kl_logp, kl_ref_logp, beta=0.1, w_d=1.0, w_u=1.0):
       """The roadmap study's KTO core (TRL 1.19 KTOTrainer's formulas), written out independently."""
       z0 = (kl_logp - kl_ref_logp).mean().detach().clamp(min=0)
       lr = logp - ref_logp
       loss = torch.where(
           desirable, w_d * (1 - torch.sigmoid(beta * (lr - z0))), w_u * (1 - torch.sigmoid(beta * (z0 - lr)))
       )
       return loss.mean()


   def test_the_dataset_yields_unpaired_rows_and_counts_the_labels(tmp_path):
       tokenizer = _make_tokenizer(tmp_path)
       data = _dataset(tokenizer, labels=[bool(v) for v in np.array(_LABELS)])
       prompts, completions, labels = next(iter(data.train_loader))
       assert prompts.dtype == completions.dtype == torch.long and labels.dtype == torch.bool
       assert prompts.shape == (4, 8) and completions.shape == (4, 8) and labels.shape == (4,)
       assert (data.n_desirable, data.n_undesirable) == (4, 4)
       assert _dataset(tokenizer, labels=list(np.array(_LABELS))).n_desirable == 4  # numpy.bool_ labels


   @pytest.mark.parametrize(
       ("changes", "message"),
       [
           (
               {"labels": [1, 0, 1, 1, 1, 0, 0, 0]},
               r"labels must be bools \(True = desirable\), got 1 of type int at index 0",
           ),
           ({"labels": _LABELS[:7]}, r"prompts, completions, labels must align — got 8 / 8 / 7"),
           ({"batch_sizes": (7, None, None)}, r"the training split of 8 rows in batches of 7 leaves a batch of one row"),
           ({"batch_sizes": (1, None, None)}, r"the training split of 8 rows in batches of 1 leaves a batch of one row"),
           ({"max_completion_len": 0}, r"max_completion_len"),
       ],
       ids=["int-labels", "misaligned", "one-row-tail", "batch-of-one", "length"],
   )
   def test_the_dataset_refuses_bad_rows(changes, message, tmp_path):
       with pytest.raises(ValueError, match=message):
           _dataset(_make_tokenizer(tmp_path), **changes)


   @pytest.mark.parametrize("weights", [(1.0, 1.0), (1.0, 0.4)])
   def test_kto_objective_loss_follows_the_formula(weights, tmp_path):
       tokenizer = _make_tokenizer(tmp_path)
       set_seed(0)
       policy, ref_model = _make_model(tokenizer), _make_model(tokenizer)
       P, Y, labels = next(iter(_dataset(tokenizer, batch_sizes=(8, None, None)).train_loader))
       objective = kto_objective(ref_model, desirable_weight=weights[0], undesirable_weight=weights[1], pad_token_id=1)
       objective.check_run(policy, optimizers={}, callbacks=[])
       result = objective(ObjectiveContext(model=policy, batch=(P, Y, labels), epoch_idx=0, batch_idx=0))

       score = lambda net, C: _response_logprobs(net, P, C, pad_token_id=1, prompt_packing=True)  # noqa: E731
       with torch.no_grad():
           policy.net.eval()
           expected = _c02_kto_loss(
               score(policy.net, Y),
               score(ref_model.net, Y),
               labels,
               score(policy.net, Y.roll(1, 0)),
               score(ref_model.net, Y.roll(1, 0)),
               w_d=weights[0],
               w_u=weights[1],
           )
       torch.testing.assert_close(torch.tensor(result.loss()), expected, rtol=0.0, atol=1e-6)
       assert set(result.record.extra) == {"kl", "reward_desirable", "reward_undesirable"}


   def test_kto_objective_trains_the_policy_and_keeps_the_reference(tmp_path, monkeypatch):
       monkeypatch.chdir(tmp_path)
       tokenizer = _make_tokenizer(tmp_path)
       set_seed(0)
       policy = _make_model(tokenizer)
       ref_model = copy.deepcopy(policy)
       before = {k: v.clone() for k, v in policy.net.state_dict().items()}
       run = _fit(policy, _dataset(tokenizer).train_loader, kto_objective(ref_model, pad_token_id=1))
       assert any(not torch.equal(v, before[k]) for k, v in policy.net.state_dict().items())
       assert all(torch.equal(v, before[k]) for k, v in ref_model.net.state_dict().items())
       assert not any(p.requires_grad for p in ref_model.net.parameters())
       assert os.path.isfile(os.path.join("runs", run.id, "components", "kto.reference.pt"))


   def test_kto_objective_trains_under_bfloat16_with_accumulation(tmp_path, monkeypatch):
       monkeypatch.chdir(tmp_path)
       tokenizer = _make_tokenizer(tmp_path)
       set_seed(0)
       ref_model = _make_model(tokenizer)
       policy = GenerativeNNModel(
           net_params=ref_model.net_params,
           params=NNModelParams(
               net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY, precision=PrecisionPolicy("bf16")
           ),
           tokenizer=tokenizer,
       )
       assert _fit(
           policy,
           _dataset(tokenizer, batch_sizes=(2, None, None)).train_loader,
           kto_objective(ref_model, pad_token_id=1),
           accumulate=2,
       )


   @pytest.mark.parametrize(
       ("batch", "message"),
       [
           (
               (torch.tensor([[5, 6], [5, 6]]), torch.tensor([[7, 8], [9, 10]]), torch.tensor([[7, 8], [9, 10]])),
               r"labels is a 2-D torch\.int64 tensor of shape \(2, 2\); a 2-D third entry is a paired \(prompt, chosen, "
               r"rejected\) batch: train it with dpo_objective",
           ),
           (
               (torch.tensor([[5, 6], [5, 6]]), torch.tensor([[7, 8], [9, 10]]), torch.tensor([1, 0])),
               r"labels is a 1-D torch\.int64 tensor of shape \(2,\)$",
           ),
           (
               (torch.tensor([[5, 6]]), torch.tensor([[7, 8]]), torch.tensor([True])),
               r"kto_objective needs at least 2 rows per microbatch, got 1",
           ),
           (
               (torch.tensor([[5, 6], [5, 6]]), torch.tensor([[7, 8]]), torch.tensor([True, False])),
               r"same number of rows in prompt_ids, completion_ids and labels; got 2, 1 and 2",
           ),
       ],
       ids=["paired", "int-labels", "one-row", "rows"],
   )
   def test_kto_objective_refuses_a_malformed_batch_before_any_forward(batch, message, tmp_path):
       tokenizer = _make_tokenizer(tmp_path)
       policy, ref_model = _make_model(tokenizer), _make_model(tokenizer)
       calls = []
       policy.net.register_forward_hook(lambda *args: calls.append(1))
       objective = kto_objective(ref_model, pad_token_id=1)
       with pytest.raises(ValueError, match=message):
           objective(ObjectiveContext(model=policy, batch=batch, epoch_idx=0, batch_idx=0))
       assert calls == []


   @pytest.mark.parametrize(
       ("kwargs", "error", "message"),
       [
           (
               {"ref_model": None},
               TypeError,
               r"kto_objective needs an NNModel reference \(a model with a net\), got NoneType",
           ),
           ({"beta": 0}, ValueError, r"beta must be a finite positive number, got 0"),
           ({"desirable_weight": 0.0}, ValueError, r"desirable_weight must be a finite positive number, got 0\.0"),
           ({"undesirable_weight": -1.0}, ValueError, r"undesirable_weight must be a finite positive number, got -1\.0"),
           ({"prompt_packing": "yes"}, ValueError, r"kto_objective requires prompt_packing to be a bool"),
       ],
       ids=["no-ref", "beta", "desirable", "undesirable", "packing"],
   )
   def test_kto_objective_refuses_bad_arguments(kwargs, error, message, tmp_path):
       arguments = {"ref_model": _make_model(_make_tokenizer(tmp_path))} | kwargs
       with pytest.raises(error, match=message):
           kto_objective(**arguments)


   def test_kto_names_are_exported():
       import nnx

       assert nnx.kto_objective is nnx.paradigms.kto_objective
       assert nnx.KTOObjective is nnx.paradigms.KTOObjective
       assert {"kto_objective", "KTOObjective", "NNUnpairedPreferenceDataset"} <= set(nnx.__all__)


   def test_kto_objective_spec_omits_defaults(tmp_path):
       """FEAT-182: the spec FIX-161 records in the run id names beta, and any
       other hyperparameter only when it is not at its default."""
       ref_model = _make_model(_make_tokenizer(tmp_path))
       assert kto_objective(ref_model).spec() == {"beta": 0.1}
       assert kto_objective(ref_model, beta=0.2, undesirable_weight=0.4, pad_token_id=1).spec() == {
           "beta": 0.2,
           "undesirable_weight": 0.4,
           "pad_token_id": 1,
       }


   def test_dpo_objective_points_an_unpaired_batch_to_kto(tmp_path):
       """FEAT-182: the DPO batch check (FIX-164) names kto_objective for a KTO batch."""
       from nnx import dpo_objective

       tokenizer = _make_tokenizer(tmp_path)
       policy, ref_model = _make_model(tokenizer), _make_model(tokenizer)
       batch = (torch.tensor([[5, 6], [5, 6]]), torch.tensor([[7, 8], [9, 10]]), torch.tensor([True, False]))
       with pytest.raises(
           ValueError,
           match=r"which DPO cannot train: every row needs a chosen and a rejected response; train it with kto_objective$",
       ):
           dpo_objective(ref_model, pad_token_id=1)(ObjectiveContext(model=policy, batch=batch, epoch_idx=0, batch_idx=0))
   ```

**Worker setup.** Branch from `develop` after FEAT-181, FEAT-185 and FEAT-068 (#917) have merged. `uv sync --frozen --all-extras` installs torch and `tokenizers`, which the tests need.

## Acceptance criteria

- [ ] The dataset yields `(B, 8)` `torch.long` prompt and completion ids and `(B,)` `torch.bool` labels, counts 4 desirable and 4 undesirable training rows, and accepts `numpy.bool_` labels. Check: `uv run pytest tests/test_paradigms_kto.py -k test_the_dataset_yields_unpaired_rows -q`
- [ ] The dataset refuses `int` labels, misaligned lists, a train batching that leaves a one-row batch (sizes 7 and 1 for 8 rows), and a zero length. Check: `uv run pytest tests/test_paradigms_kto.py -k test_the_dataset_refuses_bad_rows -q`
- [ ] The loss equals TRL's formula with `z0` from the rotated pairs, within `1e-6`, for weights `(1.0, 1.0)` and `(1.0, 0.4)`; the record holds `kl`, `reward_desirable` and `reward_undesirable`. Check: `uv run pytest tests/test_paradigms_kto.py -k test_kto_objective_loss_follows_the_formula -q`
- [ ] Two epochs move the policy, leave the reference unchanged and frozen, and write `runs/<id>/components/kto.reference.pt`. Check: `uv run pytest tests/test_paradigms_kto.py -k test_kto_objective_trains_the_policy_and_keeps_the_reference -q`
- [ ] A bfloat16 policy trains with `accumulate_grad_batches=2` on 2-row microbatches. Check: `uv run pytest tests/test_paradigms_kto.py -k test_kto_objective_trains_under_bfloat16_with_accumulation -q`
- [ ] A paired batch, `int` labels, a one-row microbatch and unequal row counts are refused before any forward. Check: `uv run pytest tests/test_paradigms_kto.py -k test_kto_objective_refuses_a_malformed_batch_before_any_forward -q`
- [ ] A missing reference, `beta=0`, non-positive weights and a non-bool `prompt_packing` are refused. Check: `uv run pytest tests/test_paradigms_kto.py -k test_kto_objective_refuses_bad_arguments -q`
- [ ] `nnx.kto_objective`, `nnx.KTOObjective` and `nnx.NNUnpairedPreferenceDataset` are exported. Check: `uv run pytest tests/test_paradigms_kto.py -k test_kto_names_are_exported -q`
- [ ] `spec()` names `beta`, and the other hyperparameters only when they differ from their defaults, so the run id FIX-161 derives from it stays stable when a field is added later. Check: `uv run pytest tests/test_paradigms_kto.py -k test_kto_objective_spec_omits_defaults -q`
- [ ] `dpo_objective` given a KTO batch names `kto_objective` in its refusal. Check: `uv run pytest tests/test_paradigms_kto.py -k test_dpo_objective_points_an_unpaired_batch_to_kto -q`
- [ ] The new tests fail on `develop` before the change (`ImportError: cannot import name 'NNUnpairedPreferenceDataset' from 'nnx'`). Check: `uv run pytest tests/test_paradigms_kto.py -q`
- [ ] Every DPO, preference-dataset and export test still passes. Check: `uv run pytest tests/test_paradigms_dpo.py tests/test_dataset_batch_sizes.py tests/test_params_boundary_validation.py tests/test_training_features.py tests/test_public_api_exports.py -q` (FEAT-068 (#917) renamed `tests/test_pass2_f_series.py` to `tests/test_training_features.py`)
- [ ] The catalog lists the dataset, the module, the function and the class, and `docs/api.md` is regenerated. Check: `grep -c "@api nnx.paradigms.kto_objective\|@api nnx.nn.dataset.nn_preference_dataset.NNUnpairedPreferenceDataset" scripts/docs/api_reference_catalog.txt` prints `4` and `uv run python -m scripts.docs.build_api_reference --check` passes
- [ ] `docs/dpo.md` has §10. Check: ``grep -c "^## 10. Unpaired feedback: \`kto_objective\`" docs/dpo.md`` prints `1`
- [ ] The CHANGELOG has the `### Added` bullet. Check: `grep -c "KTO trains on unpaired feedback" CHANGELOG.md` prints `1`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The docs build passes. Check: `uv run python -m scripts.docs.build_docs --check`

## Evidence

| Location | What it shows |
|---|---|
| [nn_preference_dataset.py L84-L255](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/dataset/nn_preference_dataset.py#L84-L255) | `NNPreferenceDataset`: paired rows only; the validation the new dataset follows. |
| [nn_preference_dataset.py L163-L168](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/nn/dataset/nn_preference_dataset.py#L163-L168) | The tokenizer-size lookup moved into `_tokenizer_vocab`. |
| [dpo.py L229-L248](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/paradigms/dpo.py#L229-L248) | `_unpack_preference_batch`, whose FIX-164 hint gains the `kto_objective` pointer. |
| [nnx/__init__.py L141](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/__init__.py#L141) | The dataset import the new class joins. |
| [api_reference_catalog.txt L783-L793](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L783-L793) | §5.1 dataset classes. |
| [05_kto.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/05_kto.py) | The study's KTO objective on NNx's engine and its reference loss. |
| [05_kto.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/05_kto.out) | Line 6: 94 desirable / 226 undesirable rows, weight ratio 1.04; line 7: the factory's raw error; line 8: parity 0.0; line 9: val `p_correct` 0.544, 0.652, 0.724; line 11: accumulation and bfloat16; line 12: 8.01 vs 6.82 ms per step. |
| [nnx_mapping_posttraining_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md) | Q12, P-PREF-LOSS F4: the proposed signature, z0 and refusals. |
| [roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md) | The roadmap study: KTO in the preference-loss pillar. |
| [TRL kto_trainer.py L1236-L1245](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/kto_trainer.py#L1236-L1245) | The rotated KL completions, built per batch. |
| [TRL kto_trainer.py L1531-L1572](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/kto_trainer.py#L1531-L1572) | `kl` detached and clamped at 0; the desirable and undesirable losses and weights. |
| [TRL kto_trainer.py L933-L935](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/kto_trainer.py#L933-L935) | A per-device batch of 1 is refused. |
| [TRL kto_trainer.py L1250-L1260](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/kto_trainer.py#L1250-L1260) | The weight-ratio bounds from Eq. 8 of the KTO paper. |
| #888 | FIX-131, landed in #1164: documents the DPO refusals; not edited here. |
| #981 | FEAT-132: keeps the two empty-row checks' signatures. |

## Scope

**In:** `src/nnx/paradigms/kto_objective.py`; `_tokenizer_vocab`, `_UnpairedCorpus` and `NNUnpairedPreferenceDataset`; the `kto_objective` pointer in the DPO batch check; the exports; the catalog entries; `docs/dpo.md` §10; the CHANGELOG bullet; `tests/test_paradigms_kto.py`.

**Out:**
- A warning when the weight ratio leaves `[1, 4/3]`: the objective cannot count labels; the docs give the rule and the dataset gives the counts.
- TRL's `"apo_zero_unpaired"` loss and a KL-free mode.
- Building unpaired rows from a paired dataset.
- An imperative `kto_train_step_factory`.

## Dependencies

**Blocked by:** FEAT-181 (`dpo_objective`, whose layout and helpers this objective follows, and FIX-164's batch hint through FEAT-180), FEAT-185 (`freeze_reference`, `FrozenModel`, `__nnx_components__`). The plan lists FEAT-181 only; the reference component makes FEAT-185 a dependency too. FEAT-068 (#917) (it renames `tests/test_pass2_f_series.py` to `tests/test_training_features.py`, which the criteria run).

**Blocks:** none.

**Related:** #888, #981.

Assumes FIX-161 adds `Objective.spec()` (default `None`) and records the mapping it returns in the run id through `_objective_identity`, which `NNModel.train` and `Trainer.train` call when they build the run. `KTOObjective.spec()` overrides it and returns plain `float`, `int` and `bool` values.
