---
id: FEAT-181
title: "[FEAT-181] Add dpo_objective with TRL's loss types and a single concatenated forward"
labels: ["enhancement", "area: training", "priority: P2", "roadmap: 2026-12-03"]
sources: ["PA Q12 P-PREF-LOSS F2", "PA Q3", "PA Q4", "code/post_a/03_dpo_family.py", "code/post_a/04_simpo_orpo.py"]
depends_on: ["FEAT-180", "FEAT-185"]
related_issues: [888, 981, 959, 1003]
status: READY
---

**Category:** Training · **Priority:** P2 · **Size:** L · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-181: `dpo_train_step_factory` trains one loss (sigmoid DPO), refuses mixed precision and gradient accumulation, and runs four forwards per batch. This ticket adds `nnx.dpo_objective(ref_model=None, *, loss_type="sigmoid", beta=0.1, label_smoothing=0.0, rpo_alpha=0.0, simpo_gamma=0.5, pad_token_id=None, prompt_packing=True, nonfinite="fail")`. It is an objective, so NNx's shared update engine owns the update, and gradient accumulation, bfloat16 and clipping work. It covers TRL 1.19's loss types `"sigmoid"` (cDPO with `label_smoothing`), `"hinge"`, `"ipo"`, `"robust"`, `"sigmoid_norm"`, `"simpo"` and `"orpo"`, plus an RPO term. It scores chosen and rejected responses in one forward per model, and checkpoints its reference once per run through FEAT-185. The default trains exactly like the factory, which stays unchanged.

## Context

**What happens today.** The factory's step (`src/nnx/paradigms/dpo.py` L146-L224) runs two policy forwards and two reference forwards, then the sigmoid loss only:

```python
        policy_chosen_logp = _response_logprobs(
            m.net, prompt_ids, chosen_ids, pad_token_id=pad_token_id, prompt_packing=prompt_packing
        )
        policy_rejected_logp = _response_logprobs(
            m.net, prompt_ids, rejected_ids, pad_token_id=pad_token_id, prompt_packing=prompt_packing
        )
        ...
        pi_logratios = policy_chosen_logp - policy_rejected_logp
        ref_logratios = ref_chosen_logp - ref_rejected_logp
        loss = -F.logsigmoid(beta * (pi_logratios - ref_logratios)).mean()
```

It returns `full_precision_only(imperative_step(step, paradigm="dpo"))` (L226), and `finalize_step` refuses reduced precision and accumulation (`_refuse_unsupported_knobs`, `src/nnx/_step_helpers.py` L370-L384). The roadmap study recorded the refusals and the cost (`code/post_a/03_dpo_family.out` lines 17-20, `04_simpo_orpo.out` line 6):

```
[refused] factory + accumulate_grad(2): ValueError: dpo train_step_fn does not support gradient accumulation ...
[refused] factory + bf16: PrecisionUnsupportedError: dpo_train_step_factory.<locals>.step runs in full precision only ...
per-step CPU ms (min of 5, B=16): NNx dpo_train_step_factory 9.85 | NNx PreferenceObjective 10.54 | raw 4-forward 9.71 | raw concatenated 2-forward (TRL layout) 6.19
[refused] dpo_train_step_factory(ref_model=None): TypeError: dpo_train_step_factory needs an NNModel reference (a model with a net), got NoneType
```

`docs/dpo.md` §6 (L222-L232) says so: "There's no IPO / cDPO / RPO variant" and "Mixed precision and gradient accumulation are explicitly **not** supported by the DPO step".

**Why it matters.**
- Practitioners pick the loss per dataset. cDPO and robust DPO are built for noisy labels, and IPO does not push the margin without bound. SimPO and ORPO need no reference model, so no second model is held in memory. None of these is reachable today without copying the factory.
- Any model that is not a toy trains in bfloat16 and accumulates gradients to reach a useful batch size. The factory refuses both.
- Scoring `[chosen; rejected]` in one forward per model cut the raw step from 9.71 to 6.19 ms in the study (`03_dpo_family.out` line 20).

**History.**
- The roadmap study built this objective on NNx's engine (`code/post_a/03_dpo_family.py`, `04_simpo_orpo.py`). It matched the factory over 54 steps within 1.19e-07 and matched its own reference implementation of every loss type with a difference of 0.0 (`03_dpo_family.out` lines 7-8; `04_simpo_orpo.out` lines 7-8). It trained with accumulation and bfloat16 (`03_dpo_family.out` line 19).
- The study's notes (`nnx_mapping_posttraining_a.md` Q12, P-PREF-LOSS F2) propose `dpo_objective(ref_model: NNModel | None | Literal["adapters_disabled"] = None, *, loss_type=..., beta=0.1, label_smoothing=0.0, rpo_alpha=0.0, simpo_gamma=0.5, pad_token_id=None, prompt_packing=True, concatenated=True, nonfinite="fail") -> PreferenceObjective`. This ticket differs in four places:
  - no `"adapters_disabled"` reference: that needs FEAT-183's adapter switch;
  - no `concatenated` flag: the objective always scores in one forward, and a test checks it against separate forwards;
  - the class is `DPOObjective`, next to `KDObjective` and `JEPAObjective`;
  - the module is a new `src/nnx/paradigms/dpo_objective.py`, as `jepa_objective.py` sits beside `jepa.py`.
- The notes' F3 (a `loss_type` switch on the factory) is not in the plan and is not part of this ticket.
- Three of the study's claims about TRL names are corrected here, from TRL 1.19's source:
  - TRL 1.19's `"sigmoid"` ignores `label_smoothing`. The `label_smoothing` help text says it is "used in Robust DPO, UDPO and EXO". This ticket keeps cDPO as `"sigmoid"` with `label_smoothing > 0`, as the cDPO note defines it.
  - TRL 1.19 has no `rpo_alpha`; its closest loss, `"sft"`, takes the token mean of the chosen NLL over the batch. This ticket's RPO term averages each chosen response's NLL over its own tokens, as the RPO paper does.
  - TRL's CPO trainer adds `cpo_alpha=1.0` times a chosen NLL to `"simpo"` by default. TRL's ORPO averages its NLL over the prompt and the response tokens. This ticket's `"simpo"` is the pure SimPO loss, and its ORPO NLL averages over each chosen response's tokens.
- FIX-164 makes `_unpack_preference_batch` refuse a batch that is not three 2-D `torch.long` tensors with equal rows; this objective calls it. FEAT-180 makes the response scorers compute in float32 under bfloat16; this objective relies on it.
- #888 (FIX-131) landed on develop in #1164 (`a237f15`): it documents the DPO refusals in `docs/dpo.md` §1 and §3 and the factory's `Raises:` section, and adds no section. This ticket does not edit those places. It adds §9 and rewrites three bullets of §6.
- #981 (FEAT-132, open) moves `_require_response_tokens` and `_require_prompt_tokens` behind a shared `_first_empty_row`, keeping their signatures. This objective calls both by name, so #981 needs no change for it.
- #959 (FEAT-110, open) moves `KDObjective` next to its paradigm and keeps `_own_precision` in `objectives.py`. This ticket follows that layout: the objective lives in `paradigms/` and imports `_own_precision` from `nnx.objectives`.
- #1003 (DEC-027, decided: option A) is about `train_contrastive` and does not touch DPO; it is linked because it is the other open objective-engine decision in this area.

**Background for the worker.**
- **The losses.** All of them compare the chosen response `y_w` with the rejected one `y_l` for the same prompt `x`. `P_w` and `P_l` are the policy's summed response log-probabilities, `R_w` and `R_l` the frozen reference's, `D_w = P_w - R_w`, `D_l = P_l - R_l`, `D = D_w - D_l`, `n_w` and `n_l` the two responses' token counts, `b = beta`, `e = label_smoothing`, `g = simpo_gamma`, and `σ` the logistic sigmoid.
  - **DPO** (Rafailov et al., 2023, arXiv 2305.18290): `-log σ(b·D)`. It raises the chosen response's likelihood relative to the reference more than the rejected one's.
  - **cDPO** (Mitchell, "A note on DPO with noisy preferences and relationship to IPO", 2023 technical note): assumes each label is flipped with probability `e`: `-(1 - e)·log σ(b·D) - e·log σ(-b·D)`.
  - **robust DPO** (Chowdhury et al., "Provably Robust DPO", 2024, arXiv 2403.00409): an unbiased loss under flip rate `e`: `(-(1 - e)·log σ(b·D) + e·log σ(-b·D)) / (1 - 2e)`.
  - **SLiC-HF hinge** (Zhao et al., 2023, arXiv 2305.10425): `max(0, 1 - b·D)`.
  - **IPO** (Azar et al., "A General Theoretical Paradigm to Understand Learning from Human Preferences", 2023, arXiv 2310.12036): a squared loss that does not push the margin to infinity: `(D_w/n_w - D_l/n_l - 1/(2b))²`. TRL normalises by length; its source comment says the IPO authors confirmed that choice.
  - **`sigmoid_norm`**: DPO on the length-normalised log-ratios, `-log σ(b·(D_w/n_w - D_l/n_l))`.
  - **SimPO** (Meng et al., 2024, arXiv 2405.14734): reference-free, on the mean token log-probability with a target margin: `-log σ(b·(P_w/n_w - P_l/n_l) - g)`.
  - **ORPO** (Hong et al., 2024, arXiv 2403.07691): reference-free; the chosen NLL plus an odds-ratio term: `-P_w/n_w - b·log σ(O_w - O_l)`, with `O = a - log(1 - exp(a))` the log-odds of the mean token log-probability `a = P/n`.
  - **RPO** (Pang et al., "Iterative Reasoning Preference Optimization", 2024, arXiv 2404.19733): DPO plus `rpo_alpha` times the chosen response's mean-token NLL `-P_w/n_w`.
- **TRL 1.19** (`huggingface/trl`, tag `v1.19.0`) is the naming reference. In `trl/trainer/dpo_trainer.py`: `delta_score = chosen_scores - rejected_scores` (L1489), with the log-ratios as scores for the default `f_divergence_type="reverse_kl"` (L1456-L1461); `"sigmoid"` L1493-L1494, `"hinge"` L1496-L1497, `"ipo"` L1499-L1510, `"robust"` L1534-L1537, `"sft"` L1601-L1608, `"sigmoid_norm"` L1610-L1615. SimPO: `trl/experimental/cpo/cpo_trainer.py` L711-L718. ORPO: `trl/experimental/orpo/orpo_trainer.py` L686-L690 (log-odds) and L842-L844 (`policy_nll_loss - losses.mean()`).
- **Objectives** (`src/nnx/objectives.py`). An objective is a callable `(ObjectiveContext) -> ObjectiveResult`, usually a subclass of `Objective` (L202). `ctx.model` is the policy, `ctx.batch` one microbatch. It returns `LossTerm(name, numerator, denominator, reduction="mean", weight=1.0)` items (L82): `numerator` is the **sum** over the microbatch's rows, `denominator` the row count. The engine divides by the window's total denominator, so 2 microbatches of 4 pairs give the same update as 1 batch of 8. `check_run(model, *, optimizers, callbacks)` (L219) runs before any run is reserved; raising there refuses the run. A reduced-precision run calls the objective under autocast.
- **`_own_precision(ctx, frozen)`** (`objectives.py` L468-L481): a context manager that runs a frozen model in its own inference precision, with the run's autocast suspended. `KDObjective` uses it for its teacher.
- **`pinned_eval(module)`** (`src/nnx/_step_helpers.py` L121-L134): runs a frozen model's forward in eval mode and gives the submodules' modes back afterwards.
- **Helpers in `dpo.py`** (after FIX-164 and FEAT-180): `_unpack_preference_batch(batch)` returns `(prompt_ids, chosen_ids, rejected_ids)` or raises `ValueError`; `_require_response_tokens(ids, pad, name)` and `_require_prompt_tokens(ids, pad)` refuse a row with no valid token; `_response_logprobs(net, prompt_ids, response_ids, *, pad_token_id, prompt_packing)` returns the `(B,)` summed log-probs, in float32 when the forward is bfloat16.
- **Validators** (`src/nnx/_validation.py`): `require_finite_real(value, field, *, owner, minimum, maximum, exclusive_min, exclusive_max, domain_message)` (L50) returns a float or raises `ValueError`. A NaN or infinity gets its generic message, "`{owner} requires {field} to be finite >= 0, got nan`"; an out-of-range value gets `domain_message`. `require_count` (L140) does the same for integers. `shown(value, real=True)` formats a value for a message.
- **FEAT-185** provides `freeze_reference(model, *, policy)` and `FrozenModel(model, *, name, save="once")`. An objective lists its `FrozenModel` in `__nnx_components__`, and `train` checkpoints it as the component `"dpo.reference"`.
- **Run id.** FIX-161 records an objective's optional `spec()` dict in the run id. `spec()` names `loss_type` and `beta` always, and every other hyperparameter only when it differs from its default, so adding a field later never changes an existing run id.
- **Torch floor** is `torch>=2.4`. `F.logsigmoid`, `torch.expm1`, `F.pad`, `torch.relu` and `Tensor.clamp(max=...)` all exist there.

**Proposal.**
1. Create `src/nnx/paradigms/dpo_objective.py`:

   ```python
   """The DPO loss family as an objective.

   :func:`~nnx.paradigms.dpo_train_step_factory` is an imperative step: the
   sigmoid loss only, full precision only, no gradient accumulation.
   :func:`dpo_objective` describes the same preference loss, and its
   variants, as an objective (``nnx.objectives``), so the shared update
   engine owns the update: gradient accumulation, mixed precision, gradient
   clipping and the non-finite policy work as for any objective::

       reference = copy.deepcopy(policy)  # before training
       policy.train(params=NNTrainParams(...), objective=dpo_objective(reference, pad_token_id=pad))

   Each microbatch is ``(prompt_ids, chosen_ids, rejected_ids)``, as
   :class:`nnx.NNPreferenceDataset` yields it. The policy scores the chosen
   and the rejected responses in **one** forward over the stacked
   ``[chosen; rejected]`` rows, and the reference in one more. With
   ``Δ = (log π(y_w|x) − log π_ref(y_w|x)) − (log π(y_l|x) − log π_ref(y_l|x))``
   (summed response log-probabilities), ``n_w`` / ``n_l`` the chosen / rejected token counts,
   ``β = beta`` and ``ε = label_smoothing``, each row's loss is:

   ==================  ===========================================================
   ``loss_type``       per-row loss
   ==================  ===========================================================
   ``"sigmoid"``       ``−(1 − ε)·log σ(βΔ) − ε·log σ(−βΔ)`` (DPO; cDPO when ε > 0)
   ``"hinge"``         ``max(0, 1 − βΔ)`` (SLiC)
   ``"ipo"``           ``(Δ_w/n_w − Δ_l/n_l − 1/(2β))²`` (IPO)
   ``"robust"``        ``(−(1 − ε)·log σ(βΔ) + ε·log σ(−βΔ)) / (1 − 2ε)`` (rDPO)
   ``"sigmoid_norm"``  ``−log σ(β·(Δ_w/n_w − Δ_l/n_l))``
   ``"simpo"``         ``−log σ(β·(log π(y_w|x)/n_w − log π(y_l|x)/n_l) − γ)``
   ``"orpo"``          ``−log π(y_w|x)/n_w − β·log σ(log odds_w − log odds_l)``
   ==================  ===========================================================

   with ``Δ_w`` / ``Δ_l`` the chosen / rejected log-ratio and, for ORPO,
   ``log odds = a − log(1 − exp(a))`` of the mean token log-probability
   ``a = log π(y|x)/n``. ``"simpo"`` and ``"orpo"`` use no reference.
   ``rpo_alpha > 0`` adds ``rpo_alpha · (−log π(y_w|x)/n_w)`` per row (RPO).
   """

   from __future__ import annotations

   from collections.abc import Mapping, Sequence
   from typing import Any, Literal, Optional

   import torch
   import torch.nn.functional as F

   from .._step_helpers import pinned_eval
   from .._validation import require_count, require_finite_real, shown
   from ..nn.nn_model import NNModel
   from ..nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
   from ..objectives import LossTerm, Objective, ObjectiveContext, ObjectiveResult, _own_precision
   from ..reference_models import FrozenModel, freeze_reference
   from .dpo import (
       _require_prompt_tokens,
       _require_response_tokens,
       _response_logprobs,
       _unpack_preference_batch,
   )

   __all__ = ["DPO_LOSS_TYPES", "DPOObjective", "dpo_objective"]

   DPO_LOSS_TYPES = ("sigmoid", "hinge", "ipo", "robust", "sigmoid_norm", "simpo", "orpo")
   DPOLossType = Literal["sigmoid", "hinge", "ipo", "robust", "sigmoid_norm", "simpo", "orpo"]
   _REFERENCE_FREE = ("simpo", "orpo")
   _SMOOTHED = ("sigmoid", "robust")
   _TERM = "preference"
   _RPO_TERM = "rpo_nll"


   def _log1mexp(x: torch.Tensor) -> torch.Tensor:
       """``log(1 − exp(x))`` for ``x < 0``, with ``x`` clamped below ``−1e-7``
       so a mean log-probability of exactly 0 stays finite."""
       return torch.log(-torch.expm1(x.clamp(max=-1e-7)))


   def _row_losses(
       policy_chosen: torch.Tensor,
       policy_rejected: torch.Tensor,
       ref_chosen: Optional[torch.Tensor],
       ref_rejected: Optional[torch.Tensor],
       chosen_len: torch.Tensor,
       rejected_len: torch.Tensor,
       *,
       loss_type: str,
       beta: float,
       label_smoothing: float,
       simpo_gamma: float,
   ) -> torch.Tensor:
       """The ``(B,)`` per-row losses of ``loss_type`` (see the module table)."""
       if loss_type == "simpo":
           margin = policy_chosen / chosen_len - policy_rejected / rejected_len
           return -F.logsigmoid(beta * margin - simpo_gamma)
       if loss_type == "orpo":
           chosen_mean, rejected_mean = policy_chosen / chosen_len, policy_rejected / rejected_len
           log_odds = (chosen_mean - rejected_mean) - (_log1mexp(chosen_mean) - _log1mexp(rejected_mean))
           return -chosen_mean - beta * F.logsigmoid(log_odds)
       assert ref_chosen is not None and ref_rejected is not None
       chosen_ratio, rejected_ratio = policy_chosen - ref_chosen, policy_rejected - ref_rejected
       if loss_type in ("ipo", "sigmoid_norm"):
           chosen_ratio, rejected_ratio = chosen_ratio / chosen_len, rejected_ratio / rejected_len
       if loss_type == "ipo":
           return (chosen_ratio - rejected_ratio - 1 / (2 * beta)) ** 2
       logits = beta * (chosen_ratio - rejected_ratio)
       if loss_type == "hinge":
           return torch.relu(1 - logits)
       if loss_type == "robust":
           eps = label_smoothing
           return (-(1 - eps) * F.logsigmoid(logits) + eps * F.logsigmoid(-logits)) / (1 - 2 * eps)
       # "sigmoid" and "sigmoid_norm"; label_smoothing is 0 for "sigmoid_norm".
       return -(1 - label_smoothing) * F.logsigmoid(logits) - label_smoothing * F.logsigmoid(-logits)


   def _stacked_responses(
       chosen_ids: torch.Tensor, rejected_ids: torch.Tensor, pad_token_id: Optional[int]
   ) -> torch.Tensor:
       """``[chosen; rejected]`` as one ``(2B, T)`` batch, the narrower side
       right-padded with ``pad_token_id``."""
       width = max(chosen_ids.shape[1], rejected_ids.shape[1])
       if chosen_ids.shape[1] != rejected_ids.shape[1]:
           if pad_token_id is None:
               raise ValueError(
                   "dpo_objective needs pad_token_id when chosen_ids and rejected_ids have different widths "
                   f"({chosen_ids.shape[1]} and {rejected_ids.shape[1]}): the narrower one is right-padded so both "
                   "are scored in one forward"
               )
           chosen_ids = F.pad(chosen_ids, (0, width - chosen_ids.shape[1]), value=pad_token_id)
           rejected_ids = F.pad(rejected_ids, (0, width - rejected_ids.shape[1]), value=pad_token_id)
       return torch.cat([chosen_ids, rejected_ids])


   def _token_count(ids: torch.Tensor, pad_token_id: Optional[int]) -> torch.Tensor:
       """Each row's scored response tokens, as float32 (``n``)."""
       if pad_token_id is None:
           return torch.full((ids.shape[0],), float(ids.shape[1]), device=ids.device)
       return (ids != pad_token_id).sum(dim=1).float()


   class DPOObjective(Objective):
       """The DPO loss family as an objective (see :func:`dpo_objective`)."""

       def __init__(
           self,
           ref_model: Optional[NNModel] = None,
           *,
           loss_type: DPOLossType = "sigmoid",
           beta: float = 0.1,
           label_smoothing: float = 0.0,
           rpo_alpha: float = 0.0,
           simpo_gamma: float = 0.5,
           pad_token_id: Optional[int] = None,
           prompt_packing: bool = True,
           nonfinite: str = "fail",
       ) -> None:
           super().__init__(nonfinite=nonfinite)
           owner = "dpo_objective"
           if loss_type not in DPO_LOSS_TYPES:
               raise ValueError(f"dpo_objective loss_type must be one of {', '.join(DPO_LOSS_TYPES)}, got {loss_type!r}")
           if loss_type in _REFERENCE_FREE:
               if ref_model is not None:
                   raise ValueError(f"dpo_objective loss_type={loss_type!r} uses no reference model: pass ref_model=None")
           elif not isinstance(getattr(ref_model, "net", None), torch.nn.Module):
               raise TypeError(
                   f"dpo_objective loss_type={loss_type!r} needs an NNModel reference (a model with a net), "
                   f"got {type(ref_model).__name__}"
               )
           self.beta = require_finite_real(
               beta,
               "beta",
               owner=owner,
               minimum=0,
               exclusive_min=True,
               domain_message=f"beta must be a finite positive number, got {shown(beta, real=True)}",
           )
           self.label_smoothing = require_finite_real(
               label_smoothing,
               "label_smoothing",
               owner=owner,
               minimum=0,
               maximum=0.5,
               exclusive_max=True,
               domain_message=f"label_smoothing must be in [0, 0.5), got {shown(label_smoothing, real=True)}",
           )
           if self.label_smoothing and loss_type not in _SMOOTHED:
               raise ValueError(
                   f"dpo_objective label_smoothing applies to loss_type 'sigmoid' or 'robust' only, got {loss_type!r}"
               )
           self.rpo_alpha = require_finite_real(
               rpo_alpha,
               "rpo_alpha",
               owner=owner,
               minimum=0,
               domain_message=f"rpo_alpha must be a finite non-negative number, got {shown(rpo_alpha, real=True)}",
           )
           if self.rpo_alpha and loss_type == "orpo":
               raise ValueError(
                   "dpo_objective rpo_alpha does not apply to loss_type 'orpo', whose loss already holds the chosen NLL"
               )
           self.simpo_gamma = require_finite_real(
               simpo_gamma,
               "simpo_gamma",
               owner=owner,
               minimum=0,
               domain_message=f"simpo_gamma must be a finite non-negative number, got {shown(simpo_gamma, real=True)}",
           )
           if pad_token_id is not None:
               pad_token_id = require_count(pad_token_id, "pad_token_id", owner=owner, minimum=0)
           if not isinstance(prompt_packing, bool):
               raise ValueError(
                   f"dpo_objective requires prompt_packing to be a bool, got {shown(prompt_packing)} of type "
                   f"{type(prompt_packing).__name__}"
               )
           self.loss_type: str = loss_type
           self.pad_token_id = pad_token_id
           self.prompt_packing = prompt_packing
           self.ref_model = ref_model if loss_type not in _REFERENCE_FREE else None
           # The reference's weights are checkpointed once per run (FEAT-185).
           self.reference = FrozenModel(self.ref_model, name="dpo.reference") if self.ref_model is not None else None
           self.__nnx_components__: tuple[FrozenModel, ...] = (self.reference,) if self.reference is not None else ()

       def spec(self) -> dict[str, Any]:
           """The hyperparameters that define the loss (FIX-161's run-id spec):
           ``loss_type`` and ``beta`` always, the others only when not at their default."""
           spec: dict[str, Any] = {"loss_type": self.loss_type, "beta": self.beta}
           if self.label_smoothing:
               spec["label_smoothing"] = self.label_smoothing
           if self.rpo_alpha:
               spec["rpo_alpha"] = self.rpo_alpha
           if self.loss_type == "simpo" and self.simpo_gamma != 0.5:
               spec["simpo_gamma"] = self.simpo_gamma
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
           if self.ref_model is not None:
               freeze_reference(self.ref_model, policy=model)

       def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:
           model = ctx.model
           pad, packing = self.pad_token_id, self.prompt_packing
           prompt_ids, chosen_ids, rejected_ids = _unpack_preference_batch(ctx.batch)
           prompt_ids, chosen_ids, rejected_ids = (t.to(model.device) for t in (prompt_ids, chosen_ids, rejected_ids))
           _require_response_tokens(chosen_ids, pad, "chosen")
           _require_response_tokens(rejected_ids, pad, "rejected")
           if packing:
               _require_prompt_tokens(prompt_ids, pad)
           rows = prompt_ids.shape[0]
           prompts = torch.cat([prompt_ids, prompt_ids])
           responses = _stacked_responses(chosen_ids, rejected_ids, pad)

           model.net.train()
           policy = _response_logprobs(model.net, prompts, responses, pad_token_id=pad, prompt_packing=packing)
           policy_chosen, policy_rejected = policy[:rows], policy[rows:]
           ref_chosen = ref_rejected = None
           if self.ref_model is not None:
               ref = self.ref_model
               with pinned_eval(ref.net), torch.no_grad(), _own_precision(ctx, ref):
                   both = _response_logprobs(
                       ref.net, prompts.to(ref.device), responses.to(ref.device), pad_token_id=pad, prompt_packing=packing
                   ).to(model.device)
               ref_chosen, ref_rejected = both[:rows], both[rows:]
           chosen_len, rejected_len = _token_count(chosen_ids, pad), _token_count(rejected_ids, pad)

           losses = _row_losses(
               policy_chosen,
               policy_rejected,
               ref_chosen,
               ref_rejected,
               chosen_len,
               rejected_len,
               loss_type=self.loss_type,
               beta=self.beta,
               label_smoothing=self.label_smoothing,
               simpo_gamma=self.simpo_gamma,
           )
           terms = [LossTerm(_TERM, losses.sum(), rows)]
           if self.rpo_alpha:
               terms.append(LossTerm(_RPO_TERM, (-policy_chosen / chosen_len).sum(), rows, "mean", self.rpo_alpha))

           with torch.no_grad():
               if ref_chosen is not None and ref_rejected is not None:  # implicit DPO rewards
                   reward_chosen = self.beta * (policy_chosen.detach() - ref_chosen)
                   reward_rejected = self.beta * (policy_rejected.detach() - ref_rejected)
               else:  # SimPO / ORPO: length-normalised rewards
                   reward_chosen = self.beta * policy_chosen.detach() / chosen_len
                   reward_rejected = self.beta * policy_rejected.detach() / rejected_len
               gap = float((policy_chosen.detach() - policy_rejected.detach()).mean())
               record = NNEvaluationDataPoint(
                   error=-gap,
                   extra={
                       "reward_chosen": float(reward_chosen.mean()),
                       "reward_rejected": float(reward_rejected.mean()),
                       "reward_accuracy": float((reward_chosen > reward_rejected).float().mean()),
                       "reward_margin": float((reward_chosen - reward_rejected).mean()),
                   },
               )
           return ObjectiveResult(terms, record)


   def dpo_objective(
       ref_model: Optional[NNModel] = None,
       *,
       loss_type: DPOLossType = "sigmoid",
       beta: float = 0.1,
       label_smoothing: float = 0.0,
       rpo_alpha: float = 0.0,
       simpo_gamma: float = 0.5,
       pad_token_id: Optional[int] = None,
       prompt_packing: bool = True,
       nonfinite: str = "fail",
   ) -> DPOObjective:
       """The DPO loss family (DPO, cDPO, IPO, rDPO, SLiC hinge, SimPO, ORPO, RPO) as an objective.

       Args:
           ref_model: the frozen reference policy, a model kept apart from the
               policy (``copy.deepcopy(policy)`` before training). Required for
               every ``loss_type`` but ``"simpo"`` and ``"orpo"``, which take
               ``None``. Frozen by ``check_run`` and checkpointed once per run
               as the component ``"dpo.reference"``.
           loss_type: one of :data:`DPO_LOSS_TYPES` (see the module table).
           beta: the inverse temperature ``β`` (> 0).
           label_smoothing: ``ε`` in ``[0, 0.5)``, for ``"sigmoid"`` (cDPO) and
               ``"robust"`` only.
           rpo_alpha: weight (≥ 0) of the length-normalised chosen NLL term
               ``"rpo_nll"``; not with ``"orpo"``.
           simpo_gamma: SimPO's target margin ``γ`` (≥ 0), read by
               ``"simpo"`` only.
           pad_token_id: the padding id of the batches; ``None`` when nothing
               is padded.
           prompt_packing: the response layout, as in
               :func:`~nnx.paradigms.dpo_train_step_factory`.
           nonfinite: the update engine's policy for a non-finite loss or
               gradient (``"fail"`` or ``"skip"``).

       Returns:
           A :class:`DPOObjective` returning the loss term ``"preference"``
           (and ``"rpo_nll"`` when ``rpo_alpha > 0``), each normalised by the
           number of pairs, with the record's ``reward_chosen``,
           ``reward_rejected``, ``reward_accuracy`` and ``reward_margin``.

       Raises:
           ValueError: for an unknown ``loss_type``; a ``ref_model`` with
               ``"simpo"`` or ``"orpo"``; a ``beta``, ``label_smoothing``,
               ``rpo_alpha``, ``simpo_gamma``, ``pad_token_id`` or
               ``prompt_packing`` outside its domain; ``label_smoothing`` with a
               loss other than ``"sigmoid"`` or ``"robust"``; ``rpo_alpha``
               with ``"orpo"``.
           TypeError: if a reference-based ``loss_type`` gets a ``ref_model``
               without a ``net`` module.
       """
       return DPOObjective(
           ref_model,
           loss_type=loss_type,
           beta=beta,
           label_smoothing=label_smoothing,
           rpo_alpha=rpo_alpha,
           simpo_gamma=simpo_gamma,
           pad_token_id=pad_token_id,
           prompt_packing=prompt_packing,
           nonfinite=nonfinite,
       )
   ```

   Notes on the code:
   - Every per-row loss of `_row_losses` matches the module table. The only clamp is in `_log1mexp`, which keeps `log(1 - exp(a))` finite when a mean log-probability is exactly 0, as TRL's ORPO `log1mexp` does.
   - Token counts `n_w`, `n_l` come from the unpadded responses. They are at least 1, because `_require_response_tokens` refuses a response with no valid token before any forward.
   - `_stacked_responses` right-pads the narrower of `chosen_ids` and `rejected_ids` with `pad_token_id`, so one `(2B, T)` batch holds both. Padding positions are not scored, so the summed log-probs equal the separate forwards' values. Without a pad id the widths must match.
   - The reference forward runs under `pinned_eval`, `torch.no_grad()` and `_own_precision`, so it never trains, keeps its modes, and runs in its own precision under a bfloat16 run.
   - `check_run` calls `freeze_reference(self.ref_model, policy=model)` (FEAT-185), so a reference that is, lies inside or shares parameters with the policy is refused before any run directory exists.
   - The record's `error` is minus the mean chosen-minus-rejected log-prob gap, as the factory reports it. The factory's three reward metrics are kept, and `reward_margin` is added.
2. Exports (after FEAT-180's edits to the same lines):
   1. `src/nnx/paradigms/__init__.py`:
      - after `from .dpo import dpo_train_step_factory, response_logprobs` add `from .dpo_objective import DPO_LOSS_TYPES, DPOObjective, dpo_objective`;
      - in `__all__`, after `"response_logprobs",` add `"DPOObjective",`, `"dpo_objective",` and `"DPO_LOSS_TYPES",`;
      - in the module docstring, after the `response_logprobs` bullet, add:

        ```
          - :func:`dpo_objective` / :class:`DPOObjective` — the DPO loss
            family (DPO, cDPO, IPO, robust DPO, SLiC hinge, SimPO, ORPO, RPO)
            as an objective: accumulation and mixed precision work, and the
            reference is checkpointed once per run.
        ```
   2. `src/nnx/__init__.py`: in the `from .paradigms import (...)` block (L207-L226) add `DPO_LOSS_TYPES,` and `DPOObjective,` before `JEPAObjective,`, and `dpo_objective,` before `dpo_train_step_factory,`. In `__all__`, after `"response_logprobs",` (added by FEAT-180 after `"dpo_train_step_factory",`, L553) add `"DPOObjective",`, `"dpo_objective",` and `"DPO_LOSS_TYPES",`.

   `tests/test_public_api_exports.py` checks exports by subset, so it needs no change.
3. `scripts/docs/api_reference_catalog.txt` §14.6 (L1031-L1035): after FEAT-180's `@api nnx.paradigms.dpo.response_logprobs` add, each entry separated by a blank line:

   ```
   @api nnx.paradigms.dpo_objective members=

   @api nnx.paradigms.dpo_objective.dpo_objective

   @api nnx.paradigms.dpo_objective.DPOObjective
   ```

   The first entry renders the module docstring with the loss table. Then run `uv run python -m scripts.docs.build_api_reference`.
4. `docs/dpo.md`:
   1. In §6, replace the three bullets from `- The training step does two forward passes through the policy and` through `  contract raises rather than silently dropping these knobs).` (L222-L232) with:

      ```
      - `dpo_train_step_factory` does two forward passes through the policy and
        two through the reference, per batch. `dpo_objective` (§9) scores the
        chosen and the rejected responses together, in one forward per model.
        For a `~7B` parameter model on a single GPU, these forwards dominate
        memory and time. Production stacks cache reference log-probs offline
        or share the reference with the policy via LoRA.
      - `dpo_train_step_factory` trains the sigmoid loss only. `dpo_objective`
        (§9) adds cDPO, IPO, robust DPO, the SLiC hinge, a length-normalised
        sigmoid, SimPO, ORPO and RPO. There is no offline reference log-prob
        cache and no PEFT integration (no LoRA-DPO).
      - Mixed precision and gradient accumulation are explicitly **not**
        supported by `dpo_train_step_factory` (the
        [paradigm finalize_step](https://github.com/thekaveh/NNx/blob/main/src/nnx/_step_helpers.py)
        contract raises rather than silently dropping these knobs).
        `dpo_objective` (§9) supports both.
      ```

      The bullet `- No multi-GPU / multi-node sharding.` (L233) stays.
   2. Append this section at the end of the file, after FEAT-180's §8:

      ````
      ## 9. The DPO loss family as an objective: `dpo_objective`

      `nnx.dpo_objective` is the objective form of the DPO loss and its variants.
      Pass it as `objective=` instead of a `train_step_fn=`. NNx's shared update
      engine then owns the update, so gradient accumulation
      (`NNOptimParams.accumulate_grad_batches`), mixed precision
      (`NNModelParams(precision=...)`), gradient clipping and the non-finite
      policy work as for any objective. The policy scores the chosen and the
      rejected responses in one forward over the stacked rows, and the reference
      in one more.

      ```python
      import copy
      from nnx import NNOptimParams, NNTrainParams, Optims, dpo_objective

      ref_model = copy.deepcopy(policy)  # before training
      policy.train(
          params=NNTrainParams(
              n_epochs=5,
              train_loader=preferences.train_loader,  # the dataset of §3
              optim=NNOptimParams(name=Optims.ADAM, max_lr=5e-5, momentum=(0.9, 0.999),
                                  weight_decay=0.0, accumulate_grad_batches=2),
          ),
          objective=dpo_objective(ref_model, loss_type="ipo", beta=0.1, pad_token_id=1),
      )
      ```

      Notation: `P_w` and `P_l` are the policy's summed log-probabilities of the
      chosen and the rejected response, `R_w` and `R_l` the reference's,
      `D_w = P_w - R_w`, `D_l = P_l - R_l`, `D = D_w - D_l`, `n_w` and `n_l` the
      two responses' token counts, `b = beta`, `e = label_smoothing`,
      `g = simpo_gamma` and `σ` the logistic sigmoid. Each pair's loss is:

      | `loss_type` | Per-pair loss | Method |
      |---|---|---|
      | `"sigmoid"` (default) | `-(1 - e)·log σ(b·D) - e·log σ(-b·D)` | DPO; cDPO when `e > 0` |
      | `"hinge"` | `max(0, 1 - b·D)` | SLiC-HF hinge |
      | `"ipo"` | `(D_w/n_w - D_l/n_l - 1/(2b))²` | IPO |
      | `"robust"` | `(-(1 - e)·log σ(b·D) + e·log σ(-b·D)) / (1 - 2e)` | robust DPO |
      | `"sigmoid_norm"` | `-log σ(b·(D_w/n_w - D_l/n_l))` | length-normalised DPO |
      | `"simpo"` | `-log σ(b·(P_w/n_w - P_l/n_l) - g)` | SimPO (no reference) |
      | `"orpo"` | `-P_w/n_w - b·log σ(O_w - O_l)` | ORPO (no reference) |

      For ORPO, `O = a - log(1 - exp(a))` is the log-odds of a response's mean
      token log-probability `a = P/n`. `rpo_alpha > 0` adds a second term,
      `"rpo_nll"`, worth `rpo_alpha · (-P_w/n_w)` per pair (RPO); it does not
      combine with `"orpo"`, whose loss already holds that term.

      - `"simpo"` and `"orpo"` take `ref_model=None`; every other loss type
        needs a reference. The reference is frozen when training starts (a
        reference that shares parameters with the policy is refused first) and
        is checkpointed once per run as the component `"dpo.reference"`.
      - `label_smoothing` applies to `"sigmoid"` and `"robust"` only, in
        `[0, 0.5)`.
      - The names follow TRL 1.19's `DPOConfig.loss_type`, with four
        differences. TRL's `"sigmoid"` ignores `label_smoothing`; here it gives
        cDPO. TRL's CPO trainer adds a chosen NLL to `"simpo"` by default
        (`cpo_alpha=1.0`); here `"simpo"` is the pure SimPO loss. TRL's ORPO
        averages its NLL over the prompt and the response tokens; here it
        averages over each chosen response's tokens. TRL has no `rpo_alpha`.
      - The record carries `reward_chosen`, `reward_rejected`,
        `reward_accuracy` and `reward_margin`: the implicit rewards
        `b·(P - R)`, or `b·P/n` for `"simpo"` and `"orpo"`.
      - `dpo_train_step_factory` is unchanged. The default `dpo_objective`
        (`"sigmoid"`, no smoothing) trains exactly as the factory does.
      ````
5. `CHANGELOG.md`, `## [Unreleased]` → `### Added` (L65): add at the end of the list, after FEAT-180's bullet:

   ```
   - **`nnx.dpo_objective` trains the DPO loss family through the update engine.** `dpo_objective(ref_model=None, *, loss_type="sigmoid", beta=0.1, label_smoothing=0.0, rpo_alpha=0.0, simpo_gamma=0.5, pad_token_id=None, prompt_packing=True, nonfinite="fail")` is an objective with TRL's loss types `"sigmoid"` (cDPO with `label_smoothing`), `"hinge"`, `"ipo"`, `"robust"`, `"sigmoid_norm"`, `"simpo"` and `"orpo"`, plus an RPO term (`rpo_alpha`). Gradient accumulation and mixed precision work, chosen and rejected responses are scored in one forward per model, and the reference is checkpointed once per run as the component `"dpo.reference"`. The default trains exactly like `dpo_train_step_factory`, which is unchanged.
   ```
6. Append these tests to `tests/test_paradigms_dpo.py`, after FEAT-180's. They use the module's helpers `_make_tokenizer`, `_make_model` (pad id 1) and `_preference_loader` (L35-L97), and its existing imports:

   ```python
   # ---------- the DPO loss family as an objective (FEAT-181) ----------


   def _objective_fit(policy, loader, objective, *, n_epochs=2, accumulate=1, lr=0.05):
       return policy.train(
           params=NNTrainParams(
               n_epochs=n_epochs,
               seed=0,
               overwrite_existing=True,
               train_loader=loader,
               optim=NNOptimParams(
                   name=Optims.SGD, max_lr=lr, momentum=0.0, weight_decay=0.0, accumulate_grad_batches=accumulate
               ),
           ),
           objective=objective,
       )


   def _objective_result(objective, policy, batch):
       from nnx.objectives import ObjectiveContext

       return objective(ObjectiveContext(model=policy, batch=batch, epoch_idx=0, batch_idx=0))


   def _formula_losses(pc, pr, rc, rr, lc, lr, *, loss_type, beta=0.1, eps=0.0, gamma=0.5, alpha=0.0):
       """The per-row losses of the roadmap study's preference core, written out
       independently of nnx (TRL 1.19's formulas; cDPO and RPO as in their papers)."""
       import torch.nn.functional as F

       nll_c = -pc / lc
       if loss_type == "simpo":
           return -F.logsigmoid(beta * (pc / lc - pr / lr) - gamma)
       if loss_type == "orpo":
           ac, ar = pc / lc, pr / lr
           log1mexp = lambda x: torch.log(-torch.expm1(x.clamp(max=-1e-7)))  # noqa: E731
           return nll_c - beta * F.logsigmoid((ac - ar) - (log1mexp(ac) - log1mexp(ar)))
       cl, rl = pc - rc, pr - rr
       if loss_type in ("ipo", "sigmoid_norm"):
           cl, rl = cl / lc, rl / lr
       h = beta * (cl - rl)
       loss = {
           "sigmoid": lambda: -(1 - eps) * F.logsigmoid(h) - eps * F.logsigmoid(-h),
           "sigmoid_norm": lambda: -F.logsigmoid(h),
           "robust": lambda: (-(1 - eps) * F.logsigmoid(h) + eps * F.logsigmoid(-h)) / (1 - 2 * eps),
           "ipo": lambda: ((cl - rl) - 1 / (2 * beta)) ** 2,
           "hinge": lambda: torch.relu(1 - h),
       }[loss_type]()
       return loss + alpha * nll_c


   def test_dpo_objective_sigmoid_trains_exactly_like_the_factory(tmp_path, monkeypatch):
       """FEAT-181: the default objective follows dpo_train_step_factory's
       trajectory: same weights after 2 epochs, within 1e-6."""
       from nnx import dpo_objective

       monkeypatch.chdir(tmp_path)
       tokenizer = _make_tokenizer(tmp_path)
       set_seed(0)
       base = _make_model(tokenizer)
       loader = _preference_loader(tokenizer, n_pairs=8, batch_size=4)

       by_factory, by_objective = copy.deepcopy(base), copy.deepcopy(base)
       factory_ref, objective_ref = copy.deepcopy(base), copy.deepcopy(base)
       by_factory.train(
           params=NNTrainParams(
               n_epochs=2,
               seed=0,
               overwrite_existing=True,
               train_loader=loader,
               optim=NNOptimParams(name=Optims.SGD, max_lr=0.05, momentum=0.0, weight_decay=0.0),
           ),
           train_step_fn=dpo_train_step_factory(factory_ref, beta=0.1, pad_token_id=1),
       )
       _objective_fit(by_objective, loader, dpo_objective(objective_ref, beta=0.1, pad_token_id=1))
       moved = False
       for key, value in by_factory.net.state_dict().items():
           torch.testing.assert_close(by_objective.net.state_dict()[key], value, rtol=0.0, atol=1e-6)
           moved = moved or not torch.equal(value, base.net.state_dict()[key])
       assert moved


   @pytest.mark.parametrize(
       ("loss_type", "kwargs"),
       [
           ("sigmoid", {}),
           ("sigmoid", {"label_smoothing": 0.2}),
           ("hinge", {}),
           ("ipo", {}),
           ("robust", {"label_smoothing": 0.2}),
           ("sigmoid_norm", {}),
           ("sigmoid", {"rpo_alpha": 0.5}),
           ("simpo", {"beta": 2.0, "simpo_gamma": 0.5}),
           ("orpo", {}),
       ],
       ids=["sigmoid", "cdpo", "hinge", "ipo", "robust", "sigmoid_norm", "rpo", "simpo", "orpo"],
   )
   def test_dpo_objective_losses_follow_the_formulas(loss_type, kwargs, tmp_path):
       """FEAT-181: every loss type equals its formula, computed from separate
       chosen and rejected forwards (the objective stacks them in one)."""
       from nnx import dpo_objective
       from nnx.paradigms.dpo import _response_logprobs

       tokenizer = _make_tokenizer(tmp_path)
       set_seed(0)
       policy, ref_model = _make_model(tokenizer), _make_model(tokenizer)
       P, C, R = next(iter(_preference_loader(tokenizer, n_pairs=8, batch_size=8)))
       C = C[:, :5]  # chosen and rejected of different widths: the objective pads the narrower one
       reference_free = loss_type in ("simpo", "orpo")
       objective = dpo_objective(None if reference_free else ref_model, loss_type=loss_type, pad_token_id=1, **kwargs)
       objective.check_run(policy, optimizers={}, callbacks=[])
       result = _objective_result(objective, policy, (P, C, R))

       score = lambda net, Y: _response_logprobs(net, P, Y, pad_token_id=1, prompt_packing=True)  # noqa: E731
       with torch.no_grad():
           pc, pr = score(policy.net.eval(), C), score(policy.net, R)
           rc, rr = (None, None) if reference_free else (score(ref_model.net, C), score(ref_model.net, R))
       lc, lr = (C != 1).sum(1).float(), (R != 1).sum(1).float()
       beta = kwargs.get("beta", 0.1)
       expected = _formula_losses(
           pc,
           pr,
           rc,
           rr,
           lc,
           lr,
           loss_type=loss_type,
           beta=beta,
           eps=kwargs.get("label_smoothing", 0.0),
           gamma=kwargs.get("simpo_gamma", 0.5),
           alpha=kwargs.get("rpo_alpha", 0.0),
       ).mean()
       torch.testing.assert_close(torch.tensor(result.loss()), expected, rtol=0.0, atol=1e-6)
       assert [term.name for term in result.terms] == (
           ["preference", "rpo_nll"] if "rpo_alpha" in kwargs else ["preference"]
       )
       assert set(result.record.extra) == {"reward_chosen", "reward_rejected", "reward_accuracy", "reward_margin"}


   def test_dpo_objective_runs_one_forward_per_model(tmp_path):
       """FEAT-181: the chosen and rejected responses are scored in one
       policy forward and one reference forward (the factory runs four)."""
       from nnx import dpo_objective

       tokenizer = _make_tokenizer(tmp_path)
       set_seed(0)
       policy, ref_model = _make_model(tokenizer), _make_model(tokenizer)
       calls = {"policy": [], "reference": []}
       policy.net.register_forward_hook(lambda m, i, o: calls["policy"].append(tuple(i[0].shape)))
       ref_model.net.register_forward_hook(lambda m, i, o: calls["reference"].append(tuple(i[0].shape)))
       objective = dpo_objective(ref_model, pad_token_id=1)
       objective.check_run(policy, optimizers={}, callbacks=[])
       _objective_result(objective, policy, next(iter(_preference_loader(tokenizer, n_pairs=4, batch_size=4))))
       assert calls == {"policy": [(8, 16)], "reference": [(8, 16)]}


   def test_dpo_objective_accumulates_exactly(tmp_path, monkeypatch):
       """FEAT-181: two microbatches of 4 pairs under accumulate_grad_batches=2
       train exactly like one batch of 8 (the factory refuses accumulation)."""
       from nnx import dpo_objective

       monkeypatch.chdir(tmp_path)
       tokenizer = _make_tokenizer(tmp_path)
       set_seed(0)
       base = _make_model(tokenizer)
       P, C, R = next(iter(_preference_loader(tokenizer, n_pairs=8, batch_size=8)))
       split, whole = copy.deepcopy(base), copy.deepcopy(base)
       _objective_fit(
           split,
           DataLoader(TensorDataset(P, C, R), batch_size=4),
           dpo_objective(copy.deepcopy(base), pad_token_id=1),
           n_epochs=1,
           accumulate=2,
       )
       _objective_fit(
           whole,
           DataLoader(TensorDataset(P, C, R), batch_size=8),
           dpo_objective(copy.deepcopy(base), pad_token_id=1),
           n_epochs=1,
       )
       for key, value in whole.net.state_dict().items():
           torch.testing.assert_close(split.net.state_dict()[key], value, rtol=0.0, atol=1e-6)


   def test_dpo_objective_trains_under_bfloat16(tmp_path, monkeypatch):
       """FEAT-181: a bf16 policy trains (the factory raises PrecisionUnsupportedError);
       the reference runs in its own precision and stays unchanged."""
       from nnx import PrecisionPolicy, dpo_objective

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
       before = {k: v.clone() for k, v in ref_model.net.state_dict().items()}
       run = _objective_fit(
           policy,
           _preference_loader(tokenizer, n_pairs=8, batch_size=4),
           dpo_objective(ref_model, pad_token_id=1),
           accumulate=2,
       )
       assert run is not None
       for key, value in ref_model.net.state_dict().items():
           assert torch.equal(value, before[key]), key
       assert not any(p.requires_grad for p in ref_model.net.parameters())


   def test_dpo_objective_checkpoints_its_reference_once(tmp_path, monkeypatch):
       """FEAT-181: the reference is the component "dpo.reference", written once
       per run (FEAT-185); a reference-free loss registers none."""
       import os

       from nnx import ComponentRegistry, dpo_objective

       monkeypatch.chdir(tmp_path)
       tokenizer = _make_tokenizer(tmp_path)
       set_seed(0)
       policy, ref_model = _make_model(tokenizer), _make_model(tokenizer)
       objective = dpo_objective(ref_model, pad_token_id=1)
       assert ComponentRegistry.discover(objective).names == ("dpo.reference",)
       assert ComponentRegistry.discover(dpo_objective(loss_type="simpo", pad_token_id=1)).names == ()
       run = _objective_fit(policy, _preference_loader(tokenizer, n_pairs=4, batch_size=4), objective, n_epochs=1)
       assert os.path.isfile(os.path.join("runs", run.id, "components", "dpo.reference.pt"))


   def test_dpo_objective_refuses_a_reference_inside_the_policy_before_any_run(tmp_path, monkeypatch):
       from nnx import dpo_objective

       monkeypatch.chdir(tmp_path)
       tokenizer = _make_tokenizer(tmp_path)
       policy = _make_model(tokenizer)
       with pytest.raises(
           ValueError, match=r"the reference model must not be part of model\.net \(it is model\.net itself\)"
       ):
           _objective_fit(
               policy, _preference_loader(tokenizer, n_pairs=4, batch_size=4), dpo_objective(policy, pad_token_id=1)
           )
       assert all(p.requires_grad for p in policy.net.parameters())
       assert not (tmp_path / "runs").exists()


   @pytest.mark.parametrize(
       ("kwargs", "error", "message"),
       [
           (
               {"loss_type": "kto"},
               ValueError,
               r"loss_type must be one of sigmoid, hinge, ipo, robust, sigmoid_norm, simpo, orpo, got 'kto'",
           ),
           (
               {"ref_model": None},
               TypeError,
               r"loss_type='sigmoid' needs an NNModel reference \(a model with a net\), got NoneType",
           ),
           ({"loss_type": "simpo"}, ValueError, r"loss_type='simpo' uses no reference model: pass ref_model=None"),
           ({"beta": 0.0}, ValueError, r"beta must be a finite positive number, got 0\.0"),
           ({"label_smoothing": 0.5}, ValueError, r"label_smoothing must be in \[0, 0\.5\), got 0\.5"),
           (
               {"loss_type": "ipo", "label_smoothing": 0.1},
               ValueError,
               r"label_smoothing applies to loss_type 'sigmoid' or 'robust' only, got 'ipo'",
           ),
           ({"rpo_alpha": -1.0}, ValueError, r"rpo_alpha must be a finite non-negative number, got -1\.0"),
           (
               {"ref_model": None, "loss_type": "orpo", "rpo_alpha": 1.0},
               ValueError,
               r"rpo_alpha does not apply to loss_type 'orpo'",
           ),
           ({"simpo_gamma": float("nan")}, ValueError, r"dpo_objective requires simpo_gamma to be finite >= 0, got nan"),
           ({"pad_token_id": -1}, ValueError, r"pad_token_id"),
           ({"prompt_packing": 1}, ValueError, r"prompt_packing to be a bool, got 1 of type int"),
       ],
       ids=[
           "loss",
           "no-ref",
           "ref-free",
           "beta",
           "smoothing",
           "smoothing-loss",
           "rpo",
           "rpo-orpo",
           "gamma",
           "pad",
           "packing",
       ],
   )
   def test_dpo_objective_refuses_bad_arguments(kwargs, error, message, tmp_path):
       from nnx import dpo_objective

       arguments = {"ref_model": _make_model(_make_tokenizer(tmp_path))} | kwargs
       with pytest.raises(error, match=message):
           dpo_objective(**arguments)


   def test_dpo_objective_refuses_unequal_widths_without_a_pad_id(tmp_path):
       from nnx import dpo_objective

       tokenizer = _make_tokenizer(tmp_path)
       policy, ref_model = _make_model(tokenizer), _make_model(tokenizer)
       objective = dpo_objective(ref_model, prompt_packing=False)
       batch = (torch.tensor([[5, 6]]), torch.tensor([[7, 8, 9]]), torch.tensor([[7, 8]]))
       with pytest.raises(
           ValueError, match=r"needs pad_token_id when chosen_ids and rejected_ids have different widths \(3 and 2\)"
       ):
           _objective_result(objective, policy, batch)


   def test_dpo_objective_spec_omits_defaults():
       """FEAT-181: the spec FIX-161 records in the run id names loss_type and
       beta, and any other hyperparameter only when it is not at its default."""
       from nnx import dpo_objective

       assert dpo_objective(loss_type="simpo").spec() == {"loss_type": "simpo", "beta": 0.1}
       assert dpo_objective(loss_type="orpo", beta=0.2, pad_token_id=1, prompt_packing=False).spec() == {
           "loss_type": "orpo",
           "beta": 0.2,
           "pad_token_id": 1,
           "prompt_packing": False,
       }
   ```

**Worker setup.** Branch from `develop` after FEAT-180 and FEAT-185 have merged (FEAT-180 brings FIX-164). `uv sync --frozen --all-extras` installs torch and `tokenizers`, which the DPO tests need. The new tests train a 2-layer transformer on CPU for 1 or 2 epochs each.

## Acceptance criteria

- [ ] The default objective (`"sigmoid"`, no smoothing) trains the same weights as `dpo_train_step_factory` after 2 epochs of SGD, within `1e-6`, and the weights moved. Check: `uv run pytest tests/test_paradigms_dpo.py -k test_dpo_objective_sigmoid_trains_exactly_like_the_factory -q`
- [ ] Each of the 9 cases (`sigmoid`, `cdpo`, `hinge`, `ipo`, `robust`, `sigmoid_norm`, `rpo`, `simpo`, `orpo`) equals its formula computed from separate chosen and rejected forwards, within `1e-6`, with chosen and rejected of different widths; the terms are `["preference"]`, or `["preference", "rpo_nll"]` with `rpo_alpha`. Check: `uv run pytest tests/test_paradigms_dpo.py -k test_dpo_objective_losses_follow_the_formulas -q`
- [ ] One microbatch runs exactly one policy forward and one reference forward, each on `(2B, T)`. Check: `uv run pytest tests/test_paradigms_dpo.py -k test_dpo_objective_runs_one_forward_per_model -q`
- [ ] Two microbatches of 4 pairs with `accumulate_grad_batches=2` train the same weights as one batch of 8, within `1e-6`. Check: `uv run pytest tests/test_paradigms_dpo.py -k test_dpo_objective_accumulates_exactly -q`
- [ ] A bfloat16 policy trains with accumulation; the reference is unchanged and frozen. Check: `uv run pytest tests/test_paradigms_dpo.py -k test_dpo_objective_trains_under_bfloat16 -q`
- [ ] The reference registers as the component `"dpo.reference"` and its weights file is written; a `"simpo"` objective registers none. Check: `uv run pytest tests/test_paradigms_dpo.py -k test_dpo_objective_checkpoints_its_reference_once -q`
- [ ] A reference that is the policy is refused before any run directory exists, and the policy stays trainable. Check: `uv run pytest tests/test_paradigms_dpo.py -k test_dpo_objective_refuses_a_reference_inside_the_policy -q`
- [ ] The 11 bad-argument cases raise with the messages of the code. Check: `uv run pytest tests/test_paradigms_dpo.py -k test_dpo_objective_refuses_bad_arguments -q`
- [ ] Unequal response widths without a pad id are refused. Check: `uv run pytest tests/test_paradigms_dpo.py -k test_dpo_objective_refuses_unequal_widths_without_a_pad_id -q`
- [ ] `spec()` names `loss_type` and `beta`, and the other hyperparameters only when they differ from their defaults, so the run id FIX-161 derives from it stays stable when a field is added later. Check: `uv run pytest tests/test_paradigms_dpo.py -k test_dpo_objective_spec_omits_defaults -q`
- [ ] The new tests fail on `develop` before the change (`ImportError: cannot import name 'dpo_objective' from 'nnx'`). Check: `uv run pytest tests/test_paradigms_dpo.py -k dpo_objective -q`
- [ ] Every DPO, objective-engine and export test still passes, so `dpo_train_step_factory` is unchanged. Check: `uv run pytest tests/test_paradigms_dpo.py tests/test_objective_engine.py tests/test_reference_models.py tests/test_public_api_exports.py -q`
- [ ] The catalog lists the module, the function and the class, and `docs/api.md` is regenerated. Check: `grep -c "@api nnx.paradigms.dpo_objective" scripts/docs/api_reference_catalog.txt` prints `3` and `uv run python -m scripts.docs.build_api_reference --check` passes
- [ ] `docs/dpo.md` has §9 and §6 no longer says there is no IPO variant. Check: ``grep -c "^## 9. The DPO loss family as an objective: \`dpo_objective\`" docs/dpo.md`` prints `1` and `grep -c "There's no IPO" docs/dpo.md` prints `0`
- [ ] The CHANGELOG has the `### Added` bullet. Check: ``grep -c "nnx.dpo_objective\` trains the DPO loss family through the update engine" CHANGELOG.md`` prints `1`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The docs build passes. Check: `uv run python -m scripts.docs.build_docs --check`

## Evidence

| Location | What it shows |
|---|---|
| [dpo.py L146-L226](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/paradigms/dpo.py#L146-L226) | The factory's step: four forwards, the sigmoid loss only, `full_precision_only`. |
| [_step_helpers.py L370-L384](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_step_helpers.py#L370-L384) | `_refuse_unsupported_knobs`: reduced precision and accumulation refused. |
| [objectives.py L82-L236](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/objectives.py#L82-L236) | `LossTerm`, `ObjectiveContext`, `ObjectiveResult`, `Objective` and `check_run`. |
| [objectives.py L468-L481](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/objectives.py#L468-L481) | `_own_precision`, used for the reference forward. |
| [docs/dpo.md L214-L233](https://github.com/thekaveh/NNx/blob/a237f15/docs/dpo.md#L214-L233) | §6: "no IPO / cDPO / RPO variant", no mixed precision or accumulation. |
| [api_reference_catalog.txt L1031-L1035](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L1031-L1035) | §14.6 DPO, where the entries go. |
| [03_dpo_family.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/03_dpo_family.py) | The study's objective on NNx's engine: row losses, one concatenated forward. |
| [03_dpo_family.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/03_dpo_family.out) | Lines 7-8: factory parity 1.19e-07, every loss 0.0; lines 10-16: val p_correct 0.755 (dpo) to 0.836 (rpo); lines 17-20: the refusals and 9.71 vs 6.19 ms. |
| [04_simpo_orpo.out](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/04_simpo_orpo.out) | Line 6: the factory refuses `ref_model=None`; lines 7-8: SimPO and ORPO parity 0.0; lines 10-11: val p_correct 0.610 and 0.826. |
| [nnx_mapping_posttraining_a.md](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md) | Q12, P-PREF-LOSS F2: the proposed signature, refusals and tests. |
| [roadmap report](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md) | The roadmap study: one loss switch for the DPO family as an objective. |
| [TRL dpo_trainer.py L1489-L1615](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/dpo_trainer.py#L1489-L1615) | TRL 1.19's DPO loss types; `"sigmoid"` takes no `label_smoothing`. |
| [TRL dpo_config.py L289-L295](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/dpo_config.py#L289-L295) | `label_smoothing`: "used in Robust DPO, UDPO and EXO". |
| [TRL cpo_trainer.py L711-L718](https://github.com/huggingface/trl/blob/v1.19.0/trl/experimental/cpo/cpo_trainer.py#L711-L718) | SimPO's `logits - gamma/beta`. |
| [TRL orpo_trainer.py L686-L690](https://github.com/huggingface/trl/blob/v1.19.0/trl/experimental/orpo/orpo_trainer.py#L686-L690) | ORPO's log-odds. |
| #888 | FIX-131, landed in #1164: documents the DPO refusals in §1 and §3 and the factory's `Raises:`; not edited here. |
| #981 | FEAT-132: refactors the two empty-row checks this objective calls; their signatures stay. |
| #959 | FEAT-110: paradigm objectives live with their paradigm; `_own_precision` stays in `objectives.py`. |
| #1003 | DEC-027: `train_contrastive` keeps its own loop (option A); no overlap. |

## Scope

**In:** `src/nnx/paradigms/dpo_objective.py`, the exports, the catalog entries, `docs/dpo.md` §6 and §9, the CHANGELOG bullet, the tests.

**Out:**
- A `loss_type` switch on `dpo_train_step_factory` (the notes' F3; not in the plan).
- A reference built by disabling a LoRA policy's adapters (`"adapters_disabled"`; needs FEAT-183).
- KTO (FEAT-182); WPO, LD-DPO, EXO, BCO, NCA and TRL's other loss types; combining several loss types with weights.
- A reference log-prob cache and the TRL `f_divergence_type` options.

## Dependencies

**Blocked by:** FEAT-180 (public scorer and float32 scoring, after FIX-164's strict batch check), FEAT-185 (`freeze_reference`, `FrozenModel`, `__nnx_components__`). The plan lists FEAT-180 only; the reference component makes FEAT-185 a dependency too.

**Blocks:** FEAT-182.

**Related:** #888, #981, #959, #1003.

Assumes FIX-161 adds `Objective.spec()` (default `None`) and records the mapping it returns in the run id through `_objective_identity`, which `NNModel.train` and `Trainer.train` call when they build the run. `DPOObjective.spec()` overrides it and returns plain `str`, `float`, `int` and `bool` values.
