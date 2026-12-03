---
id: FEAT-187
title: "[FEAT-187] Add an on-policy distillation objective"
labels: ["enhancement", "area: training", "priority: P3", "roadmap: 2026-12-03"]
sources: ["PA Q12 P-RL R2 (twin)", "PA Q6", "code/post_a/06_onpolicy_distill.py"]
depends_on: ["FEAT-186"]
related_issues: [959]
status: READY
---
**Category:** Training · **Priority:** P3 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-187: NNx cannot distill a language model on the student's own samples. `kd_objective` refuses `(batch, time, vocab)` logits, and nothing samples from the student, scores the samples with a teacher and trains on them. This ticket adds `onpolicy_distill_objective(teacher, *, mode="reverse_kl", ...)` in a new `nnx.paradigms.onpolicy_distillation` module. It samples completions with `GenerativeNNModel.sample` (FEAT-166), runs a frozen teacher over the same tokens, and returns either the sampled per-token reverse KL as a policy-gradient loss (`mode="reverse_kl"`) or the generalized Jensen-Shannon divergence over the vocabulary (`mode="gkd"`, TRL 1.19's `DistillationTrainer` loss) as one `LossTerm`. It reuses FEAT-186's rollout and scoring helpers, and the teacher is held by FEAT-185's `FrozenModel`.

## Context

**What happens today.** The only logit distillation objective, `KDObjective`, scores classification rows. It calls `require_row_logits` (`src/nnx/objectives.py` L421), which refuses a language model's output (`src/nnx/_step_helpers.py` L402-L410):

```python
def require_row_logits(logits: torch.Tensor, paradigm: str) -> None:
    """The classification paradigm steps score ``(rows, classes)`` logits;
    a sequence model's ``(batch, time, vocab)`` output needs the causal-LM
    task, whose loss and metrics flatten the time axis."""
    if logits.ndim > 2:
        raise ValueError(
            f"the {paradigm} step scores (rows, classes) logits, got shape {tuple(logits.shape)}: train a "
            "sequence model with nnx.lm_tasks.CausalLMTask"
        )
```

The roadmap study (reports/NNx research and ecosystem roadmap.md, PA Q6) hit that refusal and then wrote on-policy distillation by hand as an `Objective` (`06_onpolicy_distill.out` L5-L6 and L12-L13):

```text
teacher (d=64, clean SFT) p_correct 0.992 | student (d=32, noisy SFT) p_correct 0.315, answer-slot KL(s||t) 3.388
[refused] kd_objective(teacher) on (B, T) token batches: ValueError: the kd_objective step scores (rows, classes) logits, got shape (16, 5, 16): train a sequence model with nnx.lm_tasks.CausalLMTask
per-step CPU ms (min of 5; 8 prompts x 4 samples): NNx objective 58.3 | raw loop 11.0
LOC (non-blank, non-comment): research loop 23 + core 25 | NNx today 78
```

**Why it matters.** On-policy distillation trains a small model on its own samples, with a larger teacher grading every token. The student learns from the mistakes it actually makes, which plain distillation on fixed data does not show it. The Qwen3 report (Qwen Team, "Qwen3 Technical Report", 2025, arXiv 2505.09388, Table 21) found that on-policy distillation beat RL on AIME'24 and AIME'25 (74.4 / 65.5 against 67.6 / 55.5) for about a tenth of the GPU-hours (1,800 against 17,920), as the study records (`research_posttraining_efficiency.md` L195). The study's hand-written version worked on NNx:
- `mode=rkl` moved the student from p_correct 0.315 to 0.742 in 3 epochs and matched a reference core to 0.0 (`06_onpolicy_distill.out` L7);
- `mode=gkd` reached 0.909 with answer KL 0.19 and matched to 1.5e-08 (L10).

But it took 78 lines of user code (L13), one-at-a-time `generate` calls (58.3 vs 11.0 ms per step, L12) and a hand-written teacher component. The study graded it "C today, B after P-GEN, A with P-RL R2" (PA Q6). This ticket is P-RL R2. It needs the same three pieces as GRPO (batched sampling, per-token scoring, a frozen second model), so it builds on FEAT-186.

**History.**
- No board issue covers on-policy or sequence-level distillation.
- #959 (FEAT-110, open) moves `KDObjective` from `objectives.py` to `paradigms/kd_objective.py`. `_own_precision`, which this ticket imports from `nnx.objectives`, stays there, so the two tickets change no file in common.
- `OfflineDistillationObjective` (`nnx.paradigms.offline_distillation`) trains from stored teacher probabilities on fixed data. It is not on-policy and is unchanged.

**Background for the worker.**
- **Knowledge distillation** (Hinton, Vinyals and Dean, "Distilling the Knowledge in a Neural Network", 2015, arXiv 1503.02531): train a student to match a teacher's output distribution. NNx's `kd_objective` does this for classification rows.
- **On-policy distillation** (Agarwal et al., "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes", ICLR 2024, arXiv 2306.13649, "GKD"): the *student* samples the completions and the teacher scores every token of them. The per-token divergence is the generalized Jensen-Shannon divergence with a coefficient `β`: `β = 0` is the forward KL(teacher ‖ student), `β = 1` the reverse KL(student ‖ teacher), and a value between them measures both distributions against the mixture `(1 − β)·student + β·teacher`.
- **Sampled reverse KL** (Thinking Machines Lab, "On-Policy Distillation", blog post, 2025; MiniLLM, Gu et al., "MiniLLM: Knowledge Distillation of Large Language Models", ICLR 2024, arXiv 2306.08543): reverse KL estimated from the sampled tokens only. Each token's penalty is `log p_student(token) − log p_teacher(token)`. It is trained as a policy gradient with that penalty as the negative advantage and discount 0 (each token's own penalty, no sum over later tokens). It needs no full-vocabulary distribution, so it is cheap at a large vocabulary.
- **TRL** (Hugging Face, `huggingface/trl`, version 1.19.0): `DistillationTrainer` and `DistillationConfig` (`trl/trainer/distillation_trainer.py`, `distillation_config.py`) are fully on-policy. `beta` defaults to 1.0 ("0.0 = forward KL, 0.5 = JSD, 1.0 = reverse KL", `distillation_config.py` L376-L382), `temperature` (default 1.0) applies to sampling and to the loss, and the loss is summed over completion tokens and divided by their number (`num_items_in_batch`). The experimental `trl.experimental.gkd.GKDTrainer` has the same divergence (`generalized_jsd_loss`) with `beta=0.5`, plus `lmbda`, a mix of dataset and student completions. This ticket follows the stable `DistillationTrainer`.
- **FEAT-186's helpers** (`nnx.paradigms.rl`): `_prompts_of(batch, *, owner)` reads a batch as a `(B, P)` `LongTensor` of prompt ids, or a tuple whose first item is one. `_completion_logits(forward, samples, output)` returns the `(N, C, V)` logits that predict each completion token of a `SampleBatch`, from one causal forward over each row's packed prompt and completion. FEAT-186's `GRPOObjective` is the pattern this objective follows: rollout seed, `check_run`, component state.
- **FEAT-166's `GenerativeNNModel.sample(prompts_ids, *, num_generations, max_new_tokens, temperature, top_k, top_p, stop_token_ids, seed, pad_token_id) -> SampleBatch`**: given a 2-D tensor of prompt ids it returns, on the model's device and under `torch.no_grad()`, `prompt_ids` and bool `prompt_mask` `(N, P)`, `completion_ids` and bool `completion_mask` `(N, C)` (True up to and including the stop id), with `N = B · num_generations` rows in `repeat_interleave` order.
- **FEAT-185's `FrozenModel(model, *, name, save="once")`**: a checkpointable component that writes a frozen model's weights once per run, to `runs/<run_id>/components/<name>.pt`, and puts only their digest in each checkpoint. The component registry registers the components an object lists in its `__nnx_components__` attribute (a tuple).
- **NNx objectives** (`src/nnx/objectives.py`): an `Objective` returns `ObjectiveResult(terms, record)` per microbatch. A `LossTerm(name, numerator, denominator)` gives a sum and a count, and the shared update engine divides the window's summed numerators by its summed denominators. `KDObjective` (L348) runs its teacher with `pinned_eval` (`_step_helpers.py` L122), `torch.no_grad()` and `_own_precision` (`objectives.py` L469), and freezes it with `freeze_apart` (`_step_helpers.py` L168) in `check_run`. This objective does the same.

**Proposal.**

1. **The loss formulas.** Notation for one microbatch: `N` completions of `C` steps, mask `m[i,t]` (1.0 at a real completion token, including the stop token), `y[i,t]` the sampled token, `τ = temperature`. `s = log_softmax(student_logits / τ)` and `q = log_softmax(teacher_logits / τ)` over the vocabulary; `ℓ_s = s[y]` and `ℓ_t = q[y]` are the two models' log-probabilities of the sampled token.

   | `mode` | Per-token loss `L[i,t]` | Study core (`06_onpolicy_distill.py`) | TRL 1.19 |
   |---|---|---|---|
   | `"reverse_kl"` | `−exp(ℓ_s − ℓ_s.detach()) · A`, with `A = (ℓ_t − ℓ_s).detach()`. Its value is `ℓ_s − ℓ_t` and its gradient `−A · ∇ℓ_s`. | `opd_sampled_reverse_kl_loss` (L85-L93) | none (the Thinking Machines recipe) |
   | `"gkd"`, `beta = 0` | `Σ_v exp(q)·(q − s)` = KL(teacher ‖ student) | `generalized_jsd_loss` (L96-L108) | `DistillationTrainer` loss, `beta=0.0` |
   | `"gkd"`, `beta = 1` (default) | `Σ_v exp(s)·(s − q)` = KL(student ‖ teacher) | same | `beta=1.0` |
   | `"gkd"`, `0 < beta < 1` | `beta · Σ_v exp(q)·(q − M) + (1 − beta) · Σ_v exp(s)·(s − M)`, with `M = logsumexp(s + log(1 − beta), q + log(beta))` | same | same |

   Every mode returns one `LossTerm("distill", Σ_{i,t} m·L, Σ_{i,t} m)`, so the engine divides by the update window's completion-token count, as TRL divides by `num_items_in_batch`. For one microbatch that equals the study core's masked mean.

   `beta` is refused with `mode="reverse_kl"`, where it has no meaning. The study's proposal (P-RL R2) also lists `reward_to_go`; it is left out (see Scope).

2. **New file `src/nnx/paradigms/onpolicy_distillation.py`**, final code:

   ```python
   """On-policy distillation for language models: the student samples, the teacher scores every token.

   :func:`onpolicy_distill_objective` samples completions from the student
   (the model being trained) with :meth:`GenerativeNNModel.sample`, runs a
   frozen teacher over the same tokens, and pulls the student toward the
   teacher on its own trajectories:

   * ``mode="reverse_kl"`` — the sampled per-token reverse KL as a per-token
     advantage, discount 0 (Thinking Machines, "On-Policy Distillation", 2025);
   * ``mode="gkd"`` — the generalized Jensen-Shannon divergence over the full
     vocabulary with ``beta`` (Agarwal et al., 2024), as TRL 1.19's
     ``DistillationTrainer`` computes it (``beta`` defaults to 1.0, reverse KL).
   """

   from __future__ import annotations

   from collections.abc import Mapping, Sequence
   from typing import TYPE_CHECKING, Any, Optional, cast

   import torch
   import torch.nn.functional as F

   from .._step_helpers import freeze_apart, pinned_eval
   from .._validation import require_count, require_finite_real, shown
   from ..components import ComponentSpec
   from ..nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
   from ..objectives import LossTerm, Objective, ObjectiveContext, ObjectiveResult, _own_precision
   from ..reference_models import FrozenModel
   from .rl import _completion_logits, _prompts_of

   if TYPE_CHECKING:
       from ..nn.generative_nn_model import GenerativeNNModel
       from ..nn.nn_model import NNModel

   __all__ = ["OnPolicyDistillObjective", "onpolicy_distill_objective"]

   _MODES = ("reverse_kl", "gkd")
   _STATE_KEYS = {"spec", "rollouts"}


   def generalized_jsd(student_logp: torch.Tensor, teacher_logp: torch.Tensor, beta: float) -> torch.Tensor:
       """Per-token generalized JSD summed over the vocabulary, ``(N, C)``:
       ``beta=0`` is ``KL(teacher ‖ student)``, ``beta=1`` is
       ``KL(student ‖ teacher)``, otherwise ``beta · KL(teacher ‖ m) +
       (1 − beta) · KL(student ‖ m)`` with ``m = (1 − beta) · student + beta · teacher``."""
       if beta == 0.0:
           jsd = F.kl_div(student_logp, teacher_logp, reduction="none", log_target=True)
       elif beta == 1.0:
           jsd = F.kl_div(teacher_logp, student_logp, reduction="none", log_target=True)
       else:
           b = torch.tensor(beta, dtype=student_logp.dtype, device=student_logp.device)
           mixture = torch.logsumexp(torch.stack([student_logp + torch.log1p(-b), teacher_logp + torch.log(b)]), dim=0)
           jsd = b * F.kl_div(mixture, teacher_logp, reduction="none", log_target=True) + (1 - b) * F.kl_div(
               mixture, student_logp, reduction="none", log_target=True
           )
       return jsd.sum(-1)


   class OnPolicyDistillObjective(Objective):
       """On-policy distillation as an objective (see :func:`onpolicy_distill_objective`)."""

       def __init__(
           self,
           teacher: NNModel,
           *,
           mode: str = "reverse_kl",
           beta: Optional[float] = None,
           num_generations: int = 1,
           max_new_tokens: int = 256,
           temperature: float = 1.0,
           top_k: Optional[int] = None,
           top_p: Optional[float] = None,
           stop_token_ids: Sequence[int] = (),
           seed: int = 0,
           nonfinite: str = "fail",
       ) -> None:
           super().__init__(nonfinite=nonfinite)
           owner = "onpolicy_distill_objective"
           if not isinstance(getattr(teacher, "net", None), torch.nn.Module):
               raise TypeError(f"{owner}: teacher must be a live NNModel, got {type(teacher).__name__}")
           if mode not in _MODES:
               raise ValueError(f"{owner}: mode must be 'reverse_kl' or 'gkd', got {shown(mode)}")
           if mode == "reverse_kl" and beta is not None:
               raise ValueError(f"{owner}: beta applies to mode='gkd' only, got beta={shown(beta)} with mode='reverse_kl'")
           self.beta = (
               None
               if mode == "reverse_kl"
               else require_finite_real(1.0 if beta is None else beta, "beta", owner=owner, minimum=0.0, maximum=1.0)
           )
           self.num_generations = require_count(num_generations, "num_generations", owner=owner, minimum=1)
           self.max_new_tokens = require_count(max_new_tokens, "max_new_tokens", owner=owner, minimum=1)
           self.temperature = require_finite_real(temperature, "temperature", owner=owner, minimum=0.0, exclusive_min=True)
           self.top_k = None if top_k is None else require_count(top_k, "top_k", owner=owner, minimum=1)
           self.top_p = (
               None
               if top_p is None
               else require_finite_real(top_p, "top_p", owner=owner, minimum=0.0, maximum=1.0, exclusive_min=True)
           )
           self.stop_token_ids = tuple(require_count(t, "stop_token_ids", owner=owner, minimum=0) for t in stop_token_ids)
           self.seed = require_count(seed, "seed", owner=owner, minimum=0)
           self.teacher = teacher
           self.mode = mode
           self.rollouts = 0
           # The teacher is a checkpointed component of its own, its weights stored once per run (FEAT-185).
           self.__nnx_components__: tuple[Any, ...] = (FrozenModel(teacher, name="onpolicy_distill.teacher", save="once"),)

       def check_run(
           self, model: NNModel, *, optimizers: Mapping[str, torch.optim.Optimizer], callbacks: Sequence[Any]
       ) -> None:
           """Refuse a model that cannot sample, and a teacher that is the
           student's net, lies inside it or shares a parameter with it; then
           freeze the teacher."""
           if not callable(getattr(model, "sample", None)):
               raise TypeError(
                   "onpolicy_distill_objective trains a GenerativeNNModel, which samples completions with sample(), got "
                   f"{type(model).__name__}"
               )
           freeze_apart(
               model.net,
               self.teacher.net,
               role="on-policy distillation teacher",
               remedy="pass a separately trained teacher model",
           )

       def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:
           if ctx.extra_metrics:  # no labels to score; refused before anything is sampled or updated (#875)
               raise ValueError(
                   "onpolicy_distill_objective records its loss, not labels: extra_metrics would never be called; "
                   "drop extra_metrics"
               )
           model = cast("GenerativeNNModel", ctx.model)  # check_run refused a model without sample()
           teacher = self.teacher
           prompts = _prompts_of(ctx.batch, owner="onpolicy_distill_objective")
           with torch.no_grad():
               samples = model.sample(
                   prompts.to(model.device),
                   num_generations=self.num_generations,
                   max_new_tokens=self.max_new_tokens,
                   temperature=self.temperature,
                   top_k=self.top_k,
                   top_p=self.top_p,
                   stop_token_ids=list(self.stop_token_ids),
                   seed=(self.seed * 1_000_003 + self.rollouts) % 2**63,
               )
           self.rollouts += 1
           if bool((samples.prompt_mask.sum(dim=1) < 1).any()):
               raise ValueError("onpolicy_distill_objective: a prompt has no valid token; every prompt needs at least one")
           model.net.train()
           mask = samples.completion_mask.to(torch.float32)
           student = _completion_logits(lambda ids: model._net_forward((ids,), {}), samples, ctx.full_precision)
           with pinned_eval(teacher.net), torch.no_grad(), _own_precision(ctx, teacher) as own:
               scored = _completion_logits(
                   lambda ids: teacher._net_forward((ids.to(teacher.device),), {}), samples, own.output
               )
           if scored.shape[-1] != student.shape[-1]:
               raise ValueError(
                   f"onpolicy_distill_objective: the teacher scores {scored.shape[-1]} tokens and the student "
                   f"{student.shape[-1]}: both must share one tokenizer and vocabulary"
               )
           mask = mask.to(student.device)
           student_logp = F.log_softmax(student / self.temperature, dim=-1)
           teacher_logp = F.log_softmax(scored.to(student.device, torch.float32) / self.temperature, dim=-1)
           targets = samples.completion_ids.to(student.device).unsqueeze(-1)
           s_token = student_logp.gather(-1, targets).squeeze(-1)
           t_token = teacher_logp.gather(-1, targets).squeeze(-1)
           tokens = float(mask.sum())
           if self.mode == "reverse_kl":
               advantage = (t_token - s_token).detach()  # -(log student - log teacher) per token, discount 0
               numerator = -(torch.exp(s_token - s_token.detach()) * advantage * mask).sum()
           else:
               assert self.beta is not None
               numerator = (generalized_jsd(student_logp, teacher_logp, self.beta) * mask).sum()
           record = {
               "sampled_reverse_kl": float(((s_token - t_token).detach() * mask).sum() / max(tokens, 1.0)),
               "completion_length": float(samples.completion_mask.to(torch.float32).sum(dim=1).mean()),
           }
           return ObjectiveResult((LossTerm("distill", numerator, tokens),), NNEvaluationDataPoint(extra=record))

       # ---------- checkpointable component ----------

       def _spec(self) -> dict[str, Any]:
           return {
               "objective": "onpolicy_distill",
               "mode": self.mode,
               "beta": self.beta,
               "num_generations": self.num_generations,
               "max_new_tokens": self.max_new_tokens,
               "temperature": self.temperature,
               "top_k": self.top_k,
               "top_p": self.top_p,
               "stop_token_ids": list(self.stop_token_ids),
               "seed": self.seed,
           }

       def spec(self) -> dict[str, Any]:
           """The rollout and loss settings: part of the run id (FIX-161)."""
           return self._spec()

       def component_spec(self) -> ComponentSpec:
           return ComponentSpec("rl.onpolicy_distill", version=1)

       def component_state(self) -> dict[str, Any]:
           return {"spec": self._spec(), "rollouts": self.rollouts}

       def check_component_state(self, state: Mapping[str, Any], *, version: int) -> list[str]:
           if set(state) != _STATE_KEYS:
               return [f"the on-policy distillation state has keys {sorted(state)}, expected {sorted(_STATE_KEYS)}"]
           problems: list[str] = []
           if state["spec"] != self._spec():
               problems.append(
                   f"the checkpoint's on-policy distillation objective {state['spec']!r} does not match this one {self._spec()!r}"
               )
           count = state["rollouts"]
           if isinstance(count, bool) or not isinstance(count, int) or count < 0:
               problems.append(f"malformed on-policy distillation rollout counter {count!r}")
           return problems

       def load_component_state(self, state: Mapping[str, Any], *, version: int) -> None:
           self.rollouts = int(state["rollouts"])


   def onpolicy_distill_objective(
       teacher: NNModel,
       *,
       mode: str = "reverse_kl",
       beta: Optional[float] = None,
       num_generations: int = 1,
       max_new_tokens: int = 256,
       temperature: float = 1.0,
       top_k: Optional[int] = None,
       top_p: Optional[float] = None,
       stop_token_ids: Sequence[int] = (),
       seed: int = 0,
       nonfinite: str = "fail",
   ) -> OnPolicyDistillObjective:
       """Distill a frozen teacher into the student on the student's own samples."""
       return OnPolicyDistillObjective(
           teacher,
           mode=mode,
           beta=beta,
           num_generations=num_generations,
           max_new_tokens=max_new_tokens,
           temperature=temperature,
           top_k=top_k,
           top_p=top_p,
           stop_token_ids=stop_token_ids,
           seed=seed,
           nonfinite=nonfinite,
       )
   ```

   Notes on the code, so the worker does not change them:
   - The student and the teacher are scored by FEAT-186's `_completion_logits` on the same packed rows, so the two logit tensors line up token by token. The teacher runs in its own inference precision and its logits are moved to the student's device as float32 before the log-softmax.
   - The vocabulary check runs after the first teacher forward, because only then are both output widths known. A teacher with another tokenizer but the same vocabulary size is not caught; the docs say the two must share a tokenizer.
   - The teacher is `FrozenModel(teacher, name="onpolicy_distill.teacher", save="once")` in `__nnx_components__`, so its weights are written once per run and the objective's own state is its spec and the rollout counter. On resume the component registry handles the teacher: FEAT-185 restores changed teacher weights from the run file and refuses a resume it cannot restore.
   - `__call__` refuses `extra_metrics` passed to `train()` with a `ValueError`, before anything is sampled or updated. The record has no labels to score, so the metrics would never be called. This is the rule #875 set for `kd_objective` at `alpha=1` (commit 5dcd2fe7, PR #1174), which follows the ranking task's refusal.
   - The rollout seed is `(seed · 1_000_003 + rollouts) % 2**63`, as in `grpo_objective`, so a resumed run samples what an uninterrupted one would.
   - `num_generations` defaults to 1: unlike GRPO, distillation compares no group of samples. `max_new_tokens=256` is `grpo_objective`'s default.
   - `generalized_jsd` is public (catalogued below) so a user can compute the divergence on logits of their own; it is not re-exported from `nnx`.

3. **Exports.** These go on top of FEAT-186's additions.
   - `src/nnx/paradigms/__init__.py`: add `from .onpolicy_distillation import OnPolicyDistillObjective, onpolicy_distill_objective` after `from .offline_distillation import (...)`, before FEAT-186's `from .rl import ...`. Add `"onpolicy_distill_objective", "OnPolicyDistillObjective",` to `__all__` right after FEAT-186's `"GRPOObjective",`. In the module docstring, after FEAT-186's `grpo_objective` bullet, add:

     ```text
       - :func:`onpolicy_distill_objective` / :class:`OnPolicyDistillObjective`
         — on-policy distillation: the student samples with
         :meth:`GenerativeNNModel.sample` and a frozen teacher scores every
         token (sampled reverse KL, or the generalized JSD of TRL 1.19's
         ``DistillationTrainer``).
     ```

   - `src/nnx/__init__.py`: in the `from .paradigms import (...)` block add `OnPolicyDistillObjective,` after `JEPATrainStep,` and `onpolicy_distill_objective,` after `nt_xent_loss,` (ruff's isort order). In `__all__`, change FEAT-186's comment `# On-policy RL (GRPO family)` to `# On-policy RL (GRPO family) and on-policy distillation` and add after `"GRPOObjective",`:

     ```python
         "onpolicy_distill_objective",
         "OnPolicyDistillObjective",
     ```

4. **API catalog.** In `scripts/docs/api_reference_catalog.txt`, after FEAT-186's §14.7 (it ends with `@api nnx.paradigms.rl.grpo_loss_term`) and before `## 15. Embeddings`, add:

   ```text
   ### 14.8. On-policy distillation

   Walkthrough at [Language modeling §9](lm.md#9-on-policy-distillation).

   @api nnx.paradigms.onpolicy_distillation members=

   @api nnx.paradigms.onpolicy_distillation.onpolicy_distill_objective

   @api nnx.paradigms.onpolicy_distillation.OnPolicyDistillObjective

   @api nnx.paradigms.onpolicy_distillation.generalized_jsd
   ```

   Then run `uv run python -m scripts.docs.build_api_reference`.

5. **Docs.** In `docs/lm.md`:
   - In §7 "Integrations built on the LM path", after FEAT-186's `grpo_objective` bullet, add:

     ```text
         - `onpolicy_distill_objective` on-policy distillation from a frozen teacher (see [§9](#9-on-policy-distillation)).
     ```

   - Append a new last section, after FEAT-186's §8:

     ````markdown
     ## 9. On-policy distillation

     `onpolicy_distill_objective(teacher, ...)` distills a frozen teacher into a `GenerativeNNModel` on the student's own samples. Pass it as `objective=` to `NNModel.train` or `Trainer.train`. Batches are prompt ids, as in [§8](#8-on-policy-rl-grpo-and-its-variants). For every batch the objective:

     1. samples `num_generations` completions per prompt from the student with `GenerativeNNModel.sample` (§4.8);
     2. runs the student and the frozen teacher over the same prompt and completion tokens;
     3. returns the per-token loss summed over completion tokens, which the shared update engine divides by the update window's completion-token count.

     ```python
     import torch
     from nnx import NNOptimParams, NNTrainParams, onpolicy_distill_objective

     student = ...  # a GenerativeNNModel after supervised fine-tuning
     teacher = ...  # a larger GenerativeNNModel with the same tokenizer and vocabulary

     objective = onpolicy_distill_objective(teacher, mode="reverse_kl", num_generations=4, max_new_tokens=64)
     prompts = [(torch.randint(8, 16, (4, 3)),) for _ in range(20)]  # 20 batches of 4 prompts, 3 tokens each
     student.train(
         params=NNTrainParams(n_epochs=1, train_loader=prompts, optim=NNOptimParams.builder().adamw(max_lr=1e-5).build()),
         objective=objective,
     )
     ```

     | `mode` | Per-token loss on the student's samples |
     |---|---|
     | `"reverse_kl"` (the default) | The sampled reverse KL `log p_student(token) − log p_teacher(token)` as a per-token penalty with no discount, trained as a policy gradient. It needs only the two models' log-probabilities of the sampled tokens. |
     | `"gkd"` | The generalized Jensen-Shannon divergence over the whole vocabulary, as in TRL 1.19's `DistillationTrainer`. `beta=0.0` is the forward KL(teacher ‖ student), `beta=1.0` (the default) the reverse KL(student ‖ teacher), and a value between them uses the mixture `(1 − beta)·student + beta·teacher`. |

     - `temperature` divides both models' logits, for sampling and in the loss.
     - The teacher must use the student's tokenizer and vocabulary. A teacher whose vocabulary size differs is refused on the first batch, and a teacher that is the student's net, lies inside it or shares a parameter with it is refused when training starts.
     - The teacher is frozen when training starts and stored once per run, not in every checkpoint.
     - Each step's record (`NNEvaluationDataPoint.extra`) holds `sampled_reverse_kl`, the mean of `log p_student − log p_teacher` over sampled tokens, which falls toward 0 as the student matches the teacher, and `completion_length`.
     - `mode="gkd"` holds both models' full `(completions, length, vocabulary)` log-probabilities in memory. `"reverse_kl"` reads only the sampled tokens', so it is the cheaper mode for a large vocabulary.

     Scope: the student generates every completion. There is no mix of dataset and student completions (the `lmbda` of TRL's experimental `GKDTrainer`), no reward-to-go variant, and no teacher with a different tokenizer.
     ````

6. **CHANGELOG.** Under `## [Unreleased]` → `### Added`:

   ```text
   - **`onpolicy_distill_objective`: on-policy distillation for language models.** `onpolicy_distill_objective(teacher, *, mode="reverse_kl", beta=None, num_generations=1, max_new_tokens=256, temperature=1.0, ...)` samples completions from the student with `GenerativeNNModel.sample`, scores every token with a frozen teacher, and trains on the sampled per-token reverse KL or, with `mode="gkd"`, the generalized Jensen-Shannon divergence of TRL 1.19's `DistillationTrainer` (`beta` defaults to 1.0). The teacher is stored once per run.
   ```

7. **Tests.** New file `tests/test_paradigms_onpolicy_distillation.py`. It lifts the study's reference core from `code/post_a/06_onpolicy_distill.py` L85-L108 (reformatted by ruff, otherwise unchanged) and checks both modes against it, then trains end to end through `NNModel.train`:

   ```python
   """Tests for nnx.paradigms.onpolicy_distillation (FEAT-187)."""

   from __future__ import annotations

   import contextlib
   import io

   import pytest
   import torch
   import torch.nn.functional as F

   from nnx import (
       GenerativeNNModel,
       Losses,
       Nets,
       NNModelParams,
       NNOptimParams,
       NNTrainParams,
       NNTransformerParams,
       set_seed,
   )
   from nnx.paradigms.onpolicy_distillation import generalized_jsd, onpolicy_distill_objective


   # ---- reference core, verbatim from the roadmap study's code/post_a/06_onpolicy_distill.py L85-L108 ----
   def opd_sampled_reverse_kl_loss(student_logits, teacher_logits, tokens, mask, old_logp=None):
       s_logp = student_logits.log_softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
       with torch.no_grad():
           t_logp = teacher_logits.log_softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
           adv = -(s_logp - t_logp)
       old = s_logp.detach() if old_logp is None else old_logp
       ratio = torch.exp(s_logp - old)
       m = mask.float()
       return -(ratio * adv * m).sum() / m.sum().clamp(min=1)


   def generalized_jsd_loss(student_logits, teacher_logits, mask, beta=0.5, temperature=1.0):
       s = F.log_softmax(student_logits / temperature, -1)
       t = F.log_softmax(teacher_logits / temperature, -1)
       if beta == 0:
           jsd = F.kl_div(s, t, reduction="none", log_target=True)
       elif beta == 1:
           jsd = F.kl_div(t, s, reduction="none", log_target=True)
       else:
           b = torch.tensor(beta, dtype=s.dtype)
           mix = torch.logsumexp(torch.stack([s + torch.log1p(-b), t + torch.log(b)]), 0)
           jsd = b * F.kl_div(mix, t, reduction="none", log_target=True) + (1 - b) * F.kl_div(
               mix, s, reduction="none", log_target=True
           )
       return jsd.sum(-1)[mask.bool()].mean()


   @pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
   def test_generalized_jsd_matches_the_reference_core(beta):
       g = torch.Generator().manual_seed(0)
       student = torch.randn(6, 4, 16, generator=g, requires_grad=True)
       teacher = torch.randn(6, 4, 16, generator=g)
       mask = (torch.arange(4) < torch.tensor([1, 2, 3, 4, 4, 2])[:, None]).float()
       ours = (generalized_jsd(F.log_softmax(student, -1), F.log_softmax(teacher, -1), beta) * mask).sum() / mask.sum()
       theirs = generalized_jsd_loss(student, teacher, mask, beta=beta)
       assert abs(float(ours.detach()) - float(theirs.detach())) <= 1e-6
       (a,) = torch.autograd.grad(ours, student)
       (b,) = torch.autograd.grad(theirs, student)
       assert torch.allclose(a, b, atol=1e-7)


   def test_onpolicy_distill_api_is_public():
       import nnx

       assert nnx.onpolicy_distill_objective is onpolicy_distill_objective
       assert nnx.paradigms.OnPolicyDistillObjective is nnx.OnPolicyDistillObjective
       assert {"onpolicy_distill_objective", "OnPolicyDistillObjective"} <= set(nnx.__all__) & set(nnx.paradigms.__all__)


   TARGETS = torch.tensor([4, 5, 6, 7])


   def _lm(seed, d_model=16):
       set_seed(seed)
       tp = NNTransformerParams(
           input_dim=16,
           output_dim=16,
           vocab_size=16,
           n_layers=1,
           d_model=d_model,
           n_heads=2,
           max_seq_len=16,
           hidden_dims=None,
           dropout_prob=0.0,
       )
       return GenerativeNNModel(net_params=tp, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))


   def _teacher():
       """A teacher whose next token is always one of TARGETS."""
       teacher = _lm(5, d_model=32)
       bias = torch.full((16,), -20.0)
       bias[TARGETS] = 0.0
       teacher.net.register_forward_hook(lambda module, args, out: out * 0.0 + bias)
       return teacher


   def _train(policy, objective, batches, *, epochs=1, salt="opd"):
       with contextlib.redirect_stdout(io.StringIO()):
           return policy.train(
               params=NNTrainParams(
                   n_epochs=epochs,
                   seed=0,
                   overwrite_existing=True,
                   train_loader=batches,
                   optim=NNOptimParams.builder().adamw(max_lr=1e-2).grad_clip(1.0).build(),
               ),
               objective=objective,
               salt=salt,
           )


   def _batches(n=20, b=4, seed=1):
       g = torch.Generator().manual_seed(seed)
       return [(torch.randint(8, 16, (b, 3), generator=g),) for _ in range(n)]


   @pytest.fixture(autouse=True)
   def _in_tmp_path(monkeypatch, tmp_path):
       monkeypatch.chdir(tmp_path)


   @pytest.mark.parametrize(("mode", "beta"), [("reverse_kl", None), ("gkd", None), ("gkd", 0.5)])
   def test_the_student_moves_toward_the_teacher(mode, beta, tmp_path):
       student, teacher = _lm(0), _teacher()
       objective = onpolicy_distill_objective(teacher, mode=mode, beta=beta, num_generations=4, max_new_tokens=2)
       run = _train(student, objective, _batches(), epochs=2, salt=f"{mode}{beta}")
       rkl = [i.train_edp.extra["sampled_reverse_kl"] for i in run.idps if i.train_edp is not None]
       assert objective.rollouts == 40
       assert sum(rkl[-5:]) / 5 < 0.5 * sum(rkl[:5]) / 5, rkl
       assert not any(p.requires_grad for p in teacher.net.parameters())
       assert set(objective.component_state()) == {"spec", "rollouts"}
       assert (tmp_path / "runs" / run.id / "components" / "onpolicy_distill.teacher.pt").is_file()  # once per run


   def test_reverse_kl_loss_matches_the_reference_core():
       """One microbatch of the objective equals opd_sampled_reverse_kl_loss on the same tokens."""
       from nnx.objectives import ObjectiveContext

       student, teacher = _lm(0), _teacher()
       objective = onpolicy_distill_objective(teacher, num_generations=4, max_new_tokens=3)
       objective.check_run(student, optimizers={}, callbacks=[])
       batch = _batches(n=1)[0]
       result = objective(ObjectiveContext(model=student, batch=batch, epoch_idx=0, batch_idx=0))
       samples = student.sample(batch[0], num_generations=4, max_new_tokens=3, seed=0)
       ids = torch.cat([samples.prompt_ids, samples.completion_ids], 1)
       s_logits = student.net(ids)[:, 2:-1]
       t_logits = teacher.net(ids)[:, 2:-1]
       core = opd_sampled_reverse_kl_loss(s_logits, t_logits, samples.completion_ids, samples.completion_mask)
       assert abs(result.terms[0].value - float(core)) <= 1e-6


   def test_options_are_refused():
       teacher = _teacher()
       with pytest.raises(ValueError, match="mode must be 'reverse_kl' or 'gkd', got 'forward_kl'"):
           onpolicy_distill_objective(teacher, mode="forward_kl")
       with pytest.raises(ValueError, match="beta applies to mode='gkd' only"):
           onpolicy_distill_objective(teacher, beta=0.5)
       with pytest.raises(ValueError, match="beta"):
           onpolicy_distill_objective(teacher, mode="gkd", beta=1.5)
       assert onpolicy_distill_objective(teacher, mode="gkd").beta == 1.0
       with pytest.raises(TypeError, match="teacher must be a live NNModel"):
           onpolicy_distill_objective(object())


   def test_a_teacher_with_another_vocabulary_is_refused():
       student = _lm(0)
       set_seed(1)
       tp = NNTransformerParams(
           input_dim=20,
           output_dim=20,
           vocab_size=20,
           n_layers=1,
           d_model=16,
           n_heads=2,
           max_seq_len=16,
           hidden_dims=None,
           dropout_prob=0.0,
       )
       teacher = GenerativeNNModel(net_params=tp, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))
       with pytest.raises(ValueError, match="the teacher scores 20 tokens and the student 16"):
           _train(student, onpolicy_distill_objective(teacher, max_new_tokens=2), _batches(n=1))


   def test_spec_names_every_rollout_and_loss_setting():
       objective = onpolicy_distill_objective(_teacher(), mode="gkd", beta=0.5, max_new_tokens=2)
       assert objective.spec() == objective._spec()
       assert objective.spec()["mode"] == "gkd" and objective.spec()["beta"] == 0.5


   def test_the_student_itself_is_refused_as_teacher():
       student = _lm(0)
       with pytest.raises(ValueError, match="the on-policy distillation teacher must not be part of model.net"):
           _train(student, onpolicy_distill_objective(student, max_new_tokens=2), _batches(n=1))


   def test_extra_metrics_are_refused_before_any_update():
       student = _lm(0)
       before = {key: value.clone() for key, value in student.net.state_dict().items()}
       params = NNTrainParams(
           n_epochs=1,
           seed=0,
           overwrite_existing=True,
           train_loader=_batches(n=1),
           optim=NNOptimParams.builder().adamw(max_lr=1e-2).build(),
           extra_metrics={"x": lambda y, p: 0.0},
       )
       objective = onpolicy_distill_objective(_teacher(), max_new_tokens=2)
       with contextlib.redirect_stdout(io.StringIO()), pytest.raises(ValueError, match="drop extra_metrics"):
           student.train(params=params, objective=objective, salt="metrics")
       assert all(torch.equal(value, before[key]) for key, value in student.net.state_dict().items())
   ```

   What the end-to-end tests rely on: a 1-layer `TransformerNN` student (`d_model` 16) with a 16-token vocabulary; a wider teacher (`d_model` 32) whose forward hook puts all its probability on tokens 4-7; prompts of 3 tokens drawn from ids 8-15; 2 epochs of 20 batches, so 40 rollouts. With a stand-in batched sampler the mean sampled reverse KL fell from 12.2 (first 5 steps) to 0.08 (last 5) with `reverse_kl`, from 11.4 to 0.001 with `gkd` and from 11.7 to 0.08 with `gkd`, `beta=0.5`. The test asserts only that it at least halves, so it does not depend on the exact sampling stream of FEAT-166.

**Run id.** FIX-161 (same batch, P1) makes an objective's class name and its public `spec()` part of the run id. This objective's `spec()` returns `_spec()`, so two runs that differ in any rollout or loss setting get different run ids. If FIX-161 has not merged yet, `spec()` is simply not read by the run id, and no `state()` field is added either way. On resume, `check_component_state` still compares the saved `spec` with the live one.

**Torch floor (2.4).** The code uses `F.kl_div(..., log_target=True)`, `torch.logsumexp`, `torch.log1p`, `F.log_softmax` and `Tensor.gather`, all present at torch 2.4.

**Size.** About 240 lines of module code, 195 of tests and 60 of docs, catalog and exports: M, one PR.

**Worker setup.** Branch from `develop` after FEAT-186 has merged (it needs FEAT-166 and FEAT-185 first). If FEAT-110 (#959) has merged, `KDObjective` lives in `src/nnx/paradigms/kd_objective.py` instead of `objectives.py` (the Evidence row for `objectives.py` L405-L425); nothing in this ticket's steps changes. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] `tests/test_paradigms_onpolicy_distillation.py` is written first and fails on `develop` (`ModuleNotFoundError: nnx.paradigms.onpolicy_distillation`). Check: `uv run pytest tests/test_paradigms_onpolicy_distillation.py`
- [ ] `spec()` returns the objective's rollout and loss settings (`_spec()`), which FIX-161 records in the run id. Check: `uv run pytest tests/test_paradigms_onpolicy_distillation.py::test_spec_names_every_rollout_and_loss_setting`
- [ ] `generalized_jsd` equals the study's `generalized_jsd_loss` for `beta` 0.0, 0.5 and 1.0 within 1e-6, with gradients equal within 1e-7. Check: `uv run pytest tests/test_paradigms_onpolicy_distillation.py::test_generalized_jsd_matches_the_reference_core`
- [ ] One `reverse_kl` microbatch of the objective equals the study's `opd_sampled_reverse_kl_loss` on the same tokens within 1e-6. Check: `uv run pytest tests/test_paradigms_onpolicy_distillation.py::test_reverse_kl_loss_matches_the_reference_core`
- [ ] Trained through `NNModel.train` for 40 rollouts, each of `reverse_kl`, `gkd` (default `beta` 1.0) and `gkd` with `beta=0.5` at least halves the mean sampled reverse KL (last 5 steps against the first 5). The teacher stays frozen, the objective's state holds only its spec and rollout counter, and the teacher's weights are written once, to `runs/<run_id>/components/onpolicy_distill.teacher.pt`. Check: `uv run pytest tests/test_paradigms_onpolicy_distillation.py::test_the_student_moves_toward_the_teacher`
- [ ] A bad `mode`, `beta` with `mode="reverse_kl"`, `beta` outside [0, 1], a teacher that is not a model, a teacher with another vocabulary size, the student as its own teacher, and `extra_metrics` are refused with the messages in step 2. Check: `uv run pytest tests/test_paradigms_onpolicy_distillation.py -k "refused"`
- [ ] `onpolicy_distill_objective` and `OnPolicyDistillObjective` are exported from `nnx` and `nnx.paradigms`. Check: `uv run pytest tests/test_paradigms_onpolicy_distillation.py::test_onpolicy_distill_api_is_public`
- [ ] The GRPO, objective and distillation tests still pass. Check: `uv run pytest tests/test_paradigms_rl.py tests/test_objective_engine.py tests/test_objective_resume.py tests/test_paradigms_distillation.py tests/test_public_api_exports.py`
- [ ] The catalog has §14.8 and `docs/api.md` is regenerated. Check: `grep -c "^### 14.8. On-policy distillation$" scripts/docs/api_reference_catalog.txt` prints `1`
- [ ] `docs/lm.md` has §9 and the §7 bullet. Check: `grep -c "^## 9. On-policy distillation$" docs/lm.md` prints `1` and `grep -c "on-policy distillation from a frozen teacher" docs/lm.md` prints `1`
- [ ] The CHANGELOG entry exists under `### Added`. Check: `grep -c "on-policy distillation for language models" CHANGELOG.md` prints `1`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`

## Evidence

| Location | What it shows |
|---|---|
| [_step_helpers.py L402-L410](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_step_helpers.py#L402-L410) | `require_row_logits` refuses `(batch, time, vocab)` logits. |
| [objectives.py L405-L425](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/objectives.py#L405-L425) | `KDObjective.__call__` calls it, then runs the teacher with `pinned_eval`, `no_grad` and `_own_precision`. |
| [objectives.py L468-L483](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/objectives.py#L468-L483) | `_own_precision` for the frozen teacher. |
| [_step_helpers.py L121-L132](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_step_helpers.py#L121-L132) | `pinned_eval`. |
| [_step_helpers.py L168-L188](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_step_helpers.py#L168-L188) | `freeze_apart` and its refusal message. |
| [lm.md L475-L500](https://github.com/thekaveh/NNx/blob/747ac31/docs/lm.md#L475-L500) | §7: the integrations built on the LM path. |
| [paradigms/__init__.py](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/paradigms/__init__.py) | The paradigm exports and docstring. |
| [06_onpolicy_distill.out L5-L13](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/06_onpolicy_distill.out#L5-L13) | The `kd_objective` refusal, the three modes' learning curves, parity 0.0 and 1.5e-08, 58.3 vs 11.0 ms, 78 lines of user code. |
| [06_onpolicy_distill.py L85-L108](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/06_onpolicy_distill.py#L85-L108) | The reference core the parity tests lift. |
| [06_onpolicy_distill.py L169-L226](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/06_onpolicy_distill.py#L169-L226) | The study's hand-written objective on NNx. |
| [nnx_mapping_posttraining_a.md L315-L363](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md#L315-L363) | PA Q6: on-policy distillation, findings and fit grade. |
| [nnx_mapping_posttraining_a.md L743-L749](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md#L743-L749) | P-RL R2, the proposal this ticket implements. |

## Scope

**In:** `nnx.paradigms.onpolicy_distillation` with `onpolicy_distill_objective`, `OnPolicyDistillObjective` and `generalized_jsd`; modes `reverse_kl` and `gkd`; the vocabulary, teacher and option refusals; the component state; exports, catalog §14.8, `docs/lm.md` §7 and §9, CHANGELOG and tests.

**Out:**
- `GenerativeNNModel.sample`: FEAT-166. `FrozenModel`: FEAT-185. `grpo_objective` and the shared rollout helpers: FEAT-186.
- A reward-to-go mode (the study's `rkl_togo`, the MiniLLM-style sequence signal): no ticket. The study measured it at p_correct 0.764 against 0.742 for plain reverse KL (`06_onpolicy_distill.out` L7, L9). MiniLLM's length normalisation, teacher-mixed sampling and clipping were not reproduced (PA Q6).
- TRL's experimental GKD options `lmbda` (dataset completions mixed with student samples) and `seq_kd`: no ticket.
- Distillation on fixed data for sequence models, `kd_objective` on `(batch, time, vocab)` logits (the study's P-AMP-PARADIGMS A3): no ticket.
- Teachers with a different tokenizer or vocabulary, and prompt batches of different lengths: no ticket.

## Dependencies

**Blocked by:** FEAT-186 (`grpo_objective`, `_completion_logits`, `_prompts_of`, `docs/lm.md` §8), and through it FEAT-166 (`GenerativeNNModel.sample`) and FEAT-185 (`FrozenModel`), which this objective also calls.

**Blocks:** none.

**Related:** #959 (FEAT-110), FIX-161 (records `spec()` in the run id).

Assumes FEAT-166 provides what its ticket states: `sample` accepts a 2-D `torch.long` tensor of prompts, is keyword-callable with `num_generations`, `max_new_tokens`, `temperature`, `top_k`, `top_p`, `stop_token_ids` (a list, possibly empty) and `seed`, runs under `torch.no_grad()` and returns a `SampleBatch` on the model's device with rows in `repeat_interleave` order and bool `prompt_mask` and `completion_mask`.

Assumes FEAT-185 provides `FrozenModel(model, *, name, save="once")` in the new module `src/nnx/reference_models.py` (also exported from the top-level `nnx` package), implementing the component protocol, and that the component registry registers the components an object lists in `__nnx_components__`, writing a `save="once"` component's weights to `runs/<run_id>/components/<name>.pt` once per run. The teacher is listed there as `onpolicy_distill.teacher`.
