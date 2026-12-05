---
id: FEAT-186
title: "[FEAT-186] Add a GRPO-family objective"
labels: ["enhancement", "area: training", "priority: P3", "roadmap: 2026-12-03"]
sources: ["PA Q12 P-RL R1", "PA Q1", "PA Q2", "code/post_a/01_grpo.py", "code/post_a/02_grpo_variants.py"]
depends_on: ["FEAT-166", "FEAT-185"]
related_issues: [996]
status: READY
---
**Category:** Training · **Priority:** P3 · **Size:** L · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`; measured in the roadmap study at `5235014`

## Summary

FEAT-186: NNx has no on-policy reinforcement-learning objective, so GRPO and its variants (DAPO, Dr. GRPO, GSPO, CISPO) must be written by hand around one-sequence-at-a-time `generate` calls, a private reference-freezing helper and a hand-written checkpoint component. This ticket adds `grpo_objective(reward_fn, ref_model=None, ...)` in a new `nnx.paradigms.rl` module. It samples a group of completions per prompt with `GenerativeNNModel.sample` (FEAT-166), scores them, computes group-relative advantages and returns the clipped policy-gradient loss as `LossTerm`s, with TRL 1.19's option names, defaults and normalisations. The optional frozen reference is held by FEAT-185's `FrozenModel(model, save="once")`.

## Context

**What happens today.** The LM guide puts RL out of scope (`docs/lm.md` L498-L500):

```text
- Tensor parallelism / FSDP / ZeRO sharding.
- Production-scale RLHF / PPO (DPO is the lightweight preference path
  NNx ships; full PPO is intentionally out of scope).
```

The roadmap study (reports/NNx research and ecosystem roadmap.md, PA Q1-Q2) built GRPO on today's NNx with a hand-written `Objective` and measured the cost (`01_grpo.out` L8 and L12-L13):

```text
reference weights checkpointed as component 'grpo.reference' in 8 sidecar file(s), e.g. checkpoints/q3.pt.opt.pt
per-step CPU ms (min of 5): NNx objective 61.7 | raw loop 11.7 | ratio 5.3x
  of which rollout of 32 samples: NNx generate() x32 51.0 ms vs raw batched 3.8 ms
```

**Why it matters.** GRPO with verifiable rewards (RLVR) is the standard way to post-train small language models for reasoning tasks after supervised fine-tuning. The study's NNx version learned (validation p_correct 0.315 → 0.892 in 60 steps, `01_grpo.out` L5-L6) and matched a reference core to 0.0 on the first three steps (L7). But it needed 108 lines of user code, a private freeze helper and a component written by hand (`02_grpo_variants.out` L15). Its five variants trained to 0.814-0.886 (L7-L11). With `sample()` (FEAT-166) doing the batched rollout and `FrozenModel` (FEAT-185) storing the reference once, the same run becomes one `objective=` argument. The study rated GRPO "C today, B after P-GEN, A after P-RL" (PA Q1). This ticket is P-RL R1.

**History.**
- No board issue covers GRPO, RL from rewards or on-policy training.
- DPO is the existing preference path (`dpo_train_step_factory`, `docs/dpo.md`); this ticket does not touch it. FEAT-180 → FEAT-181 → FEAT-182 (this batch) move DPO and KTO to objectives; they share no code with this ticket.
- #996 (DEC-020, decided: option A) is about DoRA adapter files; it bears on this ticket only in that a LoRA policy here persists like any other model (no adapter-only save is involved).
- FIX-173 (this batch) records "Production RLHF with asynchronous remote rollouts" as not planned ("Use TRL with a vLLM rollout server"). This ticket keeps to in-process rollouts and says so in the docs.

**Background for the worker.**
- **Policy, rollout, reward.** The *policy* is the language model being trained. A *rollout* samples completions from it for a batch of prompts. A *reward function* scores each completion with one float, for example 1.0 when an extracted answer is correct ("verifiable rewards").
- **GRPO** (Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models", 2024, arXiv 2402.03300): sample `G` completions per prompt (a *group*). Each completion's *advantage* is its reward minus the group's mean reward, divided by the group's standard deviation. No value network is needed. The loss is PPO's clipped surrogate per token.
- **PPO clipped surrogate** (Schulman et al., "Proximal Policy Optimization Algorithms", 2017, arXiv 1707.06347): with the importance weight `w = π_θ(token) / π_old(token)` and advantage `A`, the per-token loss is `−min(w·A, clip(w, 1−ε_low, 1+ε_high)·A)`. `π_old` is the policy that sampled the rollout. When each rollout is used for one update (`num_iterations=1`), `π_old = π_θ.detach()`, so `w = 1` in value but its gradient is `∇ log π_θ`.
- **k3 KL estimator** (Schulman, "Approximating KL Divergence", blog post, 2020): per token, `exp(ℓ_ref − ℓ) − (ℓ_ref − ℓ) − 1 ≥ 0`, where `ℓ` and `ℓ_ref` are the policy's and the frozen reference's log-probabilities of the sampled token. Added with weight `beta`.
- **DAPO** (Yu et al., "DAPO: An Open-Source LLM Reinforcement Learning System at Scale", 2025, arXiv 2503.14476): a larger upper clip `epsilon_high` (0.28) and a token-level mean over the whole batch, so long completions are not down-weighted. TRL's default `loss_type`.
- **Dr. GRPO** (Liu et al., "Understanding R1-Zero-Like Training: A Critical Perspective", 2025, arXiv 2503.20783): divide by a constant (completions × `max_completion_length`) instead of each completion's length, and do not divide advantages by the standard deviation.
- **GSPO** (Zheng et al., "Group Sequence Policy Optimization", 2025, arXiv 2507.18071): one importance weight per sequence, the exponential of the mean token log-ratio, with tight clips (3e-4 / 4e-4). In TRL it is `importance_sampling_level="sequence"` with `loss_type="grpo"`, not a loss type of its own.
- **CISPO** (MiniMax, "MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention", 2025, arXiv 2506.13585): clip the importance weight from above at `epsilon_high` (TRL default 5.0), detach it, and multiply by `A · log π_θ`, so clipped tokens still pass gradient.
- **TRL** (Hugging Face, repo `huggingface/trl`, version 1.19.0): `GRPOTrainer` (`trl/trainer/grpo_trainer.py`, `_compute_loss` and the advantage code in `_generate_and_score_completions`) and `GRPOConfig` (`trl/trainer/grpo_config.py`). This ticket uses its names: `num_generations`, `loss_type`, `scale_rewards`, `beta`, `epsilon`, `epsilon_high`, `num_iterations`, `importance_sampling_level`, `mask_truncated_completions`, and its defaults (`loss_type="dapo"`, `beta=0.0`, `epsilon=0.2`, `scale_rewards="group"`, CISPO's `epsilon_high=5.0`). Its own `max_completion_length` is NNx's `max_new_tokens`.
- **NNx objectives** (`src/nnx/objectives.py`): an `Objective` is called once per microbatch with an `ObjectiveContext(model, batch, epoch_idx, batch_idx, …, precision)` and returns an `ObjectiveResult(terms, record)`. A `LossTerm(name, numerator, denominator)` (L82) gives a *sum* and a *count*; NNx's shared update engine divides the sum of numerators by the sum of denominators over the accumulation window, then runs backward, gradient clipping and the optimizer step. `check_run(model, optimizers=, callbacks=)` (L219) refuses a run before it starts; `check_accumulation(accumulate_grad_batches)` refuses an accumulation setting. `ctx.full_precision(t)` returns a float16 / bfloat16 output as float32.
- **Checkpointable component** (`src/nnx/components.py`): an object with `component_spec() -> ComponentSpec(name, version)`, `component_state() -> dict`, `load_component_state(state, *, version)` and, optionally, `check_component_state(state, *, version) -> list[str]`. `NNModel.train` registers the objective as a component when it has these methods (`ComponentRegistry.discover`, `nn_model.py` L5545), saves its state in each checkpoint and restores it on resume.
- `freeze_apart(net, frozen, *, role, remedy)` (`_step_helpers.py` L168): refuses a frozen model that is `net`, lies inside it or shares a parameter with it (`ValueError("the {role} must not be part of model.net …")`), then sets `requires_grad=False` on it. `pinned_eval(module)` (L122) runs a block with the module in eval mode and restores its modes. `_own_precision(ctx, frozen)` (`objectives.py` L469) runs a frozen model in its own inference precision. `KDObjective` (L348) uses all three for its teacher. This ticket freezes the reference with FEAT-185's `freeze_reference` (below), which calls `freeze_apart` with the role `"reference model"`, and uses `pinned_eval` and `_own_precision` to run it.
- **FEAT-166's `GenerativeNNModel.sample(prompts_ids, *, num_generations, max_new_tokens, temperature, top_k, top_p, stop_token_ids, seed, pad_token_id) -> SampleBatch`**: given a 2-D tensor of prompt ids, it returns, on the model's device and under `torch.no_grad()`, `prompt_ids` `(N, P)` and `prompt_mask` `(N, P)` (bool), `completion_ids` `(N, C)` and `completion_mask` `(N, C)` (bool, True up to and including the stop id), `logprobs` `(N, C)`, `group_index` `(N,)` and `finished` `(N,)` (bool, True when the row emitted a stop id), with `N = B · num_generations` rows in `repeat_interleave` order (prompt 0's G completions first).
- **FEAT-185's `freeze_reference(model, *, policy=None)`** (module `nnx.reference_models`): with `policy`, refuses a reference that is the policy's net, lies inside it or shares a parameter with it (`ValueError("the reference model must not be part of model.net …; pass a reference kept apart from the policy (copy.deepcopy(policy) before training)")`), then freezes it and puts it in eval mode.
- **FEAT-185's `FrozenModel(model, *, name, save="once")`** (module `nnx.reference_models`): a checkpointable component that writes a frozen model's weights once per run, to `runs/<run_id>/components/<name>.pt`, and puts only their digest in each checkpoint. FEAT-185 also has the component registry register the components an object lists in its `__nnx_components__` attribute (a tuple), right after the object itself. The objective lists its reference there, so the reference is a component of its own and not part of the objective's state.
- `require_count(value, field, *, owner, minimum, domain_message=None)` and `require_finite_real(value, field, *, owner, minimum, maximum, exclusive_min, exclusive_max)` (`nnx._validation`) refuse a bad option with a `ValueError` that names the field; `shown(value)` formats the value.

**Proposal.**

1. **The loss formulas.** Notation for one microbatch: `N` completions, `C` completion steps, mask `m[i,t]` (1.0 at a real completion token, including the stop token; 0.0 at padding and, with `mask_truncated_completions=True`, on every token of a row with `finished == False`), `ℓ[i,t]` the policy's log-probability of the sampled token at `logits / temperature`, `ℓ_old` the same at the weights that sampled the rollout, `ℓ_ref` the reference's, `A[i]` the advantage, `R[i]` the reward, `G = num_generations`.

   | Step | Formula | TRL 1.19 name |
   |---|---|---|
   | Advantage, `scale_rewards="group"` | `A = (R − mean_group(R)) / (std_group(R) + 1e-4)`, std Bessel-corrected | `advantages / (std_rewards + 1e-4)` with the group `nanstd` |
   | `scale_rewards="batch"` | `A = (R − mean_group(R)) / (std_batch(R) + 1e-4)` | group mean, `nanstd(rewards)` |
   | `scale_rewards="none"` | `A = R − mean_group(R)` | no division |
   | Log ratio | `r = ℓ − ℓ_old`; `ℓ_old = ℓ.detach()` on a rollout's first use | `log_ratio` |
   | `importance_sampling_level="token"` | `w[i,t] = exp(r[i,t])` | `coef_1` |
   | `importance_sampling_level="sequence"` (GSPO) | `w[i] = exp(Σ_t m·r / max(Σ_t m, 1))`, broadcast over `t` | `log_importance_weights` |
   | grpo / dapo / dr_grpo per token | `L = −min(w·A, clamp(w, 1 − epsilon, 1 + epsilon_high)·A)` | `per_token_loss` |
   | cispo per token | `L = −clamp(w, max=epsilon_high).detach() · A · ℓ` | `clamped_ratios` |
   | KL (`beta > 0`) | `L += beta · (exp(ℓ_ref − ℓ) − (ℓ_ref − ℓ) − 1)` | `per_token_kl` |
   | `loss_type="grpo"` | `(1/N) Σ_i [Σ_t m·L / max(Σ_t m, 1)]` | `((L*mask).sum(-1)/mask.sum(-1).clamp(min=1)).mean()` |
   | `loss_type="dr_grpo"` | `Σ_{i,t} m·L / (N · max_new_tokens)` | `/(per_token_loss.size(0) * max_completion_length)` |
   | `loss_type="dapo"`, `"cispo"` | `Σ_{i,t} m·L / Σ_{i,t} m` over the accumulation window | `/ num_items_in_batch` |

   NNx expresses each aggregation as one `LossTerm("policy", numerator, denominator)` per microbatch. The engine divides the window's summed numerators by its summed denominators, which gives TRL's value over the window:
   - grpo: numerator `Σ_i (Σ_t m·L / max(Σ_t m, 1))`, denominator `N`;
   - dr_grpo: numerator `Σ m·L`, denominator `N · max_new_tokens`;
   - dapo and cispo: numerator `Σ m·L`, denominator `Σ m`.

   TRL divides grpo and dr_grpo by the number of accumulation steps; with equal-sized microbatches that equals NNx's window division. The test `test_two_microbatches_give_the_full_batch_loss` checks it.

   **GSPO is not a `loss_type`.** It is `loss_type="grpo"` with `importance_sampling_level="sequence"`, as in TRL. `loss_type="gspo"` is refused with a message that says so. TRL only warns when `importance_sampling_level="sequence"` is combined with another loss type; NNx refuses it, because the other types sum per-token terms and so weight each sequence by its length.

   **Differences from the study's script, checked.** The study's GSPO clamps the log ratio at 10, and TRL does not. NNx follows TRL; for the test inputs the clamp never binds, so values and gradients agree. The study's CISPO cap is a separate `cispo_max=5.0`; TRL and NNx use `epsilon_high`, which defaults to 5.0 for `loss_type="cispo"`.

2. **New file `src/nnx/paradigms/rl.py`**, final code:

   ```python
   """On-policy reinforcement learning for language models: the GRPO family as an objective.

   :func:`grpo_objective` samples ``num_generations`` completions per prompt
   with :meth:`GenerativeNNModel.sample`, scores them with a reward function,
   turns the rewards into group-relative advantages and returns the clipped
   policy-gradient loss as :class:`~nnx.objectives.LossTerm` s, so NNx's
   shared update engine owns backward, accumulation, mixed precision,
   clipping and the optimizer step. The names, defaults and normalizations
   follow TRL 1.19's ``GRPOTrainer`` (``loss_type``, ``scale_rewards``,
   ``beta``, ``epsilon``, ``epsilon_high``, ``num_iterations``,
   ``importance_sampling_level``, ``mask_truncated_completions``).
   """

   from __future__ import annotations

   from collections.abc import Callable, Mapping, Sequence
   from typing import TYPE_CHECKING, Any, Optional, cast

   import torch

   from .._step_helpers import pinned_eval
   from .._validation import require_count, require_finite_real, shown
   from ..components import ComponentSpec
   from ..nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
   from ..objectives import LossTerm, Objective, ObjectiveContext, ObjectiveResult, _own_precision
   from ..reference_models import FrozenModel, freeze_reference

   if TYPE_CHECKING:
       from ..nn.generative_nn_model import GenerativeNNModel
       from ..nn.nn_model import NNModel

   __all__ = ["GRPOObjective", "grpo_objective"]

   _LOSS_TYPES = ("grpo", "dapo", "dr_grpo", "cispo")
   _SCALE_REWARDS = ("group", "batch", "none")
   _LEVELS = ("token", "sequence")
   _STD_EPS = 1e-4  # TRL 1.19's guard against a zero standard deviation
   _CISPO_EPSILON_HIGH = 5.0  # TRL 1.19's default cap for loss_type="cispo"
   _STATE_KEYS = {"spec", "rollouts"}


   def group_advantages(rewards: torch.Tensor, num_generations: int, scale_rewards: str) -> torch.Tensor:
       """``(N,)`` advantages: each reward minus its prompt group's mean, divided
       by the group's (``"group"``) or the whole batch's (``"batch"``)
       Bessel-corrected standard deviation plus ``1e-4``; ``"none"`` does not
       divide. Rows are grouped ``num_generations`` at a time, in order."""
       grouped = rewards.view(-1, num_generations)
       advantages = (grouped - grouped.mean(dim=1, keepdim=True)).reshape(-1)
       if scale_rewards == "group":
           std = grouped.std(dim=1, keepdim=True).expand_as(grouped).reshape(-1)
       elif scale_rewards == "batch":
           std = rewards.std().expand_as(rewards)
       else:
           return advantages
       return advantages / (std + _STD_EPS)


   def grpo_token_loss(
       logp: torch.Tensor,
       old_logp: torch.Tensor,
       advantages: torch.Tensor,
       mask: torch.Tensor,
       *,
       loss_type: str,
       importance_sampling_level: str,
       epsilon_low: float,
       epsilon_high: float,
       beta: float,
       ref_logp: Optional[torch.Tensor],
   ) -> tuple[torch.Tensor, torch.Tensor]:
       """The masked ``(N, C)`` per-token loss and the ``(N, 1)`` or ``(N, C)``
       importance weight ``coef_1``, exactly as TRL 1.19's ``_compute_loss``."""
       log_ratio = logp - old_logp
       if importance_sampling_level == "sequence":
           log_weight = ((log_ratio * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)).unsqueeze(-1)
       else:
           log_weight = log_ratio
       coef_1 = torch.exp(log_weight)
       adv = advantages.unsqueeze(-1)
       if loss_type == "cispo":
           per_token = -torch.clamp(coef_1, max=epsilon_high).detach() * adv * logp
       else:
           coef_2 = torch.clamp(coef_1, 1 - epsilon_low, 1 + epsilon_high)
           per_token = -torch.min(coef_1 * adv, coef_2 * adv)
       if beta != 0.0:
           assert ref_logp is not None
           delta = ref_logp - logp
           per_token = per_token + beta * (torch.exp(delta) - delta - 1)
       return per_token * mask, coef_1


   def grpo_loss_term(per_token: torch.Tensor, mask: torch.Tensor, *, loss_type: str, max_new_tokens: int) -> LossTerm:
       """The ``"policy"`` term for one microbatch, so the engine's window value
       ``Σ numerators / Σ denominators`` is TRL 1.19's loss over the window."""
       rows = int(mask.shape[0])
       if loss_type == "grpo":  # mean over each completion's tokens, then over the completions
           return LossTerm("policy", (per_token.sum(-1) / mask.sum(-1).clamp(min=1.0)).sum(), rows)
       if loss_type == "dr_grpo":  # a constant normalizer: completions × max_new_tokens
           return LossTerm("policy", per_token.sum(), rows * max_new_tokens)
       return LossTerm("policy", per_token.sum(), float(mask.sum()))  # dapo, cispo: the window's tokens


   def _completion_logits(
       forward: Callable[[torch.Tensor], torch.Tensor], samples: Any, output: Callable[[torch.Tensor], torch.Tensor]
   ) -> torch.Tensor:
       """``(N, C, V)`` logits that predict each completion token, from one
       forward over packed rows ``[valid prompt | valid completion | padding]``
       (padding moved to the end, so causal attention never reads it and each
       row's first valid token sits at position 0). The logit at packed
       position ``prompt_len + j - 1`` predicts completion token ``j``."""
       ids = torch.cat([samples.prompt_ids, samples.completion_ids], dim=1)
       valid = torch.cat([samples.prompt_mask, samples.completion_mask], dim=1).bool()
       order = torch.sort((~valid).to(torch.uint8), dim=1, stable=True).indices
       prompt_lens = samples.prompt_mask.sum(dim=1).long()
       logits = forward(ids.gather(1, order))
       steps = torch.arange(samples.completion_ids.shape[1], device=logits.device)
       positions = (prompt_lens.to(logits.device).unsqueeze(1) - 1 + steps).unsqueeze(-1)
       return output(logits.gather(1, positions.expand(-1, -1, logits.shape[-1])))


   def _completion_logprobs(
       forward: Callable[[torch.Tensor], torch.Tensor],
       samples: Any,
       temperature: float,
       output: Callable[[torch.Tensor], torch.Tensor],
   ) -> torch.Tensor:
       """``(N, C)`` log-probabilities of each completion token at ``logits / temperature``."""
       picked = _completion_logits(forward, samples, output) / temperature
       targets = samples.completion_ids.to(picked.device).unsqueeze(-1)
       return picked.gather(-1, targets).squeeze(-1) - picked.logsumexp(dim=-1)


   def _prompts_of(batch: Any, *, owner: str) -> torch.Tensor:
       """The ``(B, P)`` prompt ids of a batch: the batch itself, or the first item of a tuple / list batch."""
       prompts = batch[0] if isinstance(batch, (tuple, list)) else batch
       if not isinstance(prompts, torch.Tensor) or prompts.dim() != 2 or prompts.dtype != torch.long:
           raise TypeError(
               f"{owner} reads each batch as a (B, P) LongTensor of prompt ids, or a tuple whose first item is "
               f"one, got {type(prompts).__name__}"
               + (
                   f" of shape {tuple(prompts.shape)} and dtype {prompts.dtype}"
                   if isinstance(prompts, torch.Tensor)
                   else ""
               )
           )
       return prompts


   class GRPOObjective(Objective):
       """Group Relative Policy Optimization and its variants as an objective
       (see :func:`grpo_objective`)."""

       def __init__(
           self,
           reward_fn: Callable[[Any, Any], torch.Tensor],
           ref_model: Optional[NNModel] = None,
           *,
           num_generations: int = 8,
           max_new_tokens: int = 256,
           loss_type: str = "dapo",
           importance_sampling_level: str = "token",
           scale_rewards: str = "group",
           beta: float = 0.0,
           epsilon: float = 0.2,
           epsilon_high: Optional[float] = None,
           num_iterations: int = 1,
           mask_truncated_completions: bool = False,
           temperature: float = 1.0,
           top_k: Optional[int] = None,
           top_p: Optional[float] = None,
           stop_token_ids: Sequence[int] = (),
           seed: int = 0,
           nonfinite: str = "fail",
       ) -> None:
           super().__init__(nonfinite=nonfinite)
           owner = "grpo_objective"
           if not callable(reward_fn):
               raise TypeError(f"{owner}: reward_fn must be callable, got {type(reward_fn).__name__}")
           self.num_generations = require_count(
               num_generations,
               "num_generations",
               owner=owner,
               minimum=2,
               domain_message=f"{owner}: num_generations must be at least 2, since each advantage compares the "
               f"completions of one prompt, got {shown(num_generations)}",
           )
           self.max_new_tokens = require_count(max_new_tokens, "max_new_tokens", owner=owner, minimum=1)
           if loss_type not in _LOSS_TYPES:
               raise ValueError(
                   f"{owner}: loss_type must be one of 'grpo', 'dapo', 'dr_grpo' or 'cispo', got {shown(loss_type)}. "
                   "GSPO is loss_type='grpo' with importance_sampling_level='sequence'"
               )
           if importance_sampling_level not in _LEVELS:
               raise ValueError(
                   f"{owner}: importance_sampling_level must be 'token' or 'sequence', got {shown(importance_sampling_level)}"
               )
           if importance_sampling_level == "sequence" and loss_type != "grpo":
               raise ValueError(
                   f"{owner}: importance_sampling_level='sequence' (GSPO) needs loss_type='grpo', got {loss_type!r}: "
                   "the other loss types sum per-token terms, which weights each sequence by its length"
               )
           if scale_rewards not in _SCALE_REWARDS:
               raise ValueError(f"{owner}: scale_rewards must be 'group', 'batch' or 'none', got {shown(scale_rewards)}")
           self.beta = require_finite_real(beta, "beta", owner=owner, minimum=0.0)
           if self.beta > 0 and ref_model is None:
               raise ValueError(
                   f"{owner}: beta={self.beta} needs ref_model, the frozen model the KL penalty is taken against"
               )
           if self.beta == 0 and ref_model is not None:
               raise ValueError(f"{owner}: ref_model is used only when beta > 0; pass beta > 0 or drop ref_model")
           self.epsilon = require_finite_real(
               epsilon, "epsilon", owner=owner, minimum=0.0, maximum=1.0, exclusive_min=True, exclusive_max=True
           )
           if epsilon_high is None:
               epsilon_high = _CISPO_EPSILON_HIGH if loss_type == "cispo" else self.epsilon
           self.epsilon_high = require_finite_real(
               epsilon_high, "epsilon_high", owner=owner, minimum=0.0, exclusive_min=True
           )
           self.num_iterations = require_count(num_iterations, "num_iterations", owner=owner, minimum=1)
           if type(mask_truncated_completions) is not bool:
               raise ValueError(
                   f"{owner}: mask_truncated_completions must be True or False, got {shown(mask_truncated_completions)}"
               )
           self.temperature = require_finite_real(temperature, "temperature", owner=owner, minimum=0.0, exclusive_min=True)
           self.top_k = None if top_k is None else require_count(top_k, "top_k", owner=owner, minimum=1)
           self.top_p = (
               None
               if top_p is None
               else require_finite_real(top_p, "top_p", owner=owner, minimum=0.0, maximum=1.0, exclusive_min=True)
           )
           self.stop_token_ids = tuple(require_count(t, "stop_token_ids", owner=owner, minimum=0) for t in stop_token_ids)
           self.seed = require_count(seed, "seed", owner=owner, minimum=0)
           self.reward_fn = reward_fn
           self.ref_model = ref_model
           self.loss_type = loss_type
           self.importance_sampling_level = importance_sampling_level
           self.scale_rewards = scale_rewards
           self.mask_truncated_completions = mask_truncated_completions
           self.rollouts = 0
           # The reference is a checkpointed component of its own, its weights stored once per run;
           # the component registry registers what an object lists in __nnx_components__ (FEAT-185).
           self.__nnx_components__: tuple[Any, ...] = ()
           if ref_model is not None:
               self.__nnx_components__ = (FrozenModel(ref_model, name="grpo.reference", save="once"),)
           self._cache: Optional[dict[str, Any]] = None

       # ---------- run checks ----------

       def check_run(
           self, model: NNModel, *, optimizers: Mapping[str, torch.optim.Optimizer], callbacks: Sequence[Any]
       ) -> None:
           """Refuse a model that cannot sample, and a reference that is the
           policy's net, lies inside it or shares a parameter with it; then
           freeze the reference."""
           if not callable(getattr(model, "sample", None)):
               raise TypeError(
                   f"grpo_objective trains a GenerativeNNModel, which samples completions with sample(), got "
                   f"{type(model).__name__}"
               )
           if self.ref_model is not None:
               freeze_reference(self.ref_model, policy=model)

       def check_accumulation(self, accumulate_grad_batches: int) -> None:
           if self.num_iterations > 1 and accumulate_grad_batches != 1:
               raise ValueError(
                   f"grpo_objective(num_iterations={self.num_iterations}) needs accumulate_grad_batches=1, got "
                   f"{accumulate_grad_batches}: each reuse of a rollout must be its own optimizer update"
               )

       # ---------- one microbatch ----------

       def _rollout(self, ctx: ObjectiveContext, prompts: torch.Tensor) -> dict[str, Any]:
           model = cast("GenerativeNNModel", ctx.model)  # check_run refused a model without sample()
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
               raise ValueError("grpo_objective: a prompt has no valid token; every prompt needs at least one")
           rewards = self.reward_fn(samples, ctx.batch)
           rows = int(samples.completion_ids.shape[0])
           if not isinstance(rewards, torch.Tensor) or tuple(rewards.shape) != (rows,):
               raise ValueError(
                   f"grpo_objective: reward_fn must return a ({rows},) tensor, one reward per completion, got "
                   + (f"shape {tuple(rewards.shape)}" if isinstance(rewards, torch.Tensor) else type(rewards).__name__)
               )
           rewards = rewards.detach().to(device=samples.completion_ids.device, dtype=torch.float32)
           if not bool(torch.isfinite(rewards).all()):
               raise ValueError("grpo_objective: reward_fn returned NaN or infinite rewards")
           mask = samples.completion_mask.to(torch.float32)
           lengths = mask.sum(dim=1)
           if self.mask_truncated_completions:
               mask = mask * samples.finished.to(mask.device).unsqueeze(1).to(torch.float32)
           ref_logp = None
           if self.ref_model is not None:
               ref = self.ref_model
               with pinned_eval(ref.net), torch.no_grad(), _own_precision(ctx, ref) as own:
                   ref_logp = _completion_logprobs(
                       lambda ids: ref._net_forward((ids.to(ref.device),), {}), samples, self.temperature, own.output
                   ).to(mask.device)
           grouped = rewards.view(-1, self.num_generations)
           return {
               "prompts": prompts,
               "samples": samples,
               "mask": mask,
               "advantages": group_advantages(rewards, self.num_generations, self.scale_rewards),
               "ref_logp": ref_logp,
               "old_logp": None,
               "uses": 0,
               "record": {
                   "reward": float(rewards.mean()),
                   "reward_std": float(rewards.std()),
                   "frac_reward_zero_std": float((grouped.std(dim=1) == 0).float().mean()),
                   "completion_length": float(lengths.mean()),
               },
           }

       def __call__(self, ctx: ObjectiveContext) -> ObjectiveResult:
           if ctx.extra_metrics:  # no labels to score; refused before anything is sampled or updated (#875)
               raise ValueError(
                   "grpo_objective records losses and rewards, not labels: extra_metrics would never be called; "
                   "drop extra_metrics"
               )
           prompts = _prompts_of(ctx.batch, owner="grpo_objective")
           cache = self._cache
           if cache is not None and cache["uses"] < self.num_iterations:
               if not torch.equal(prompts, cache["prompts"]):
                   raise RuntimeError(
                       f"grpo_objective(num_iterations={self.num_iterations}): use {cache['uses'] + 1} of a rollout got "
                       "another prompt batch. The train loader must yield each prompt batch num_iterations times in a "
                       "row, e.g. [batch for batch in batches for _ in range(num_iterations)]"
                   )
           else:
               cache = self._cache = self._rollout(ctx, prompts)
           cache["uses"] += 1
           model = ctx.model
           model.net.train()
           samples, mask = cache["samples"], cache["mask"]
           logp = _completion_logprobs(
               lambda ids: model._net_forward((ids,), {}), samples, self.temperature, ctx.full_precision
           )
           if cache["old_logp"] is None:  # the weights the rollout was sampled with
               cache["old_logp"] = logp.detach()
           per_token, coef_1 = grpo_token_loss(
               logp,
               cache["old_logp"],
               cache["advantages"],
               mask,
               loss_type=self.loss_type,
               importance_sampling_level=self.importance_sampling_level,
               epsilon_low=self.epsilon,
               epsilon_high=self.epsilon_high,
               beta=self.beta,
               ref_logp=cache["ref_logp"],
           )
           term = grpo_loss_term(per_token, mask, loss_type=self.loss_type, max_new_tokens=self.max_new_tokens)
           extra = dict(cache["record"])
           with torch.no_grad():
               tokens = mask.sum().clamp(min=1.0)
               weight = coef_1.expand_as(mask)
               adv = cache["advantages"].unsqueeze(-1).expand_as(mask)
               if self.loss_type == "cispo":
                   clipped = weight > self.epsilon_high
               else:
                   clipped = ((weight < 1 - self.epsilon) & (adv < 0)) | ((weight > 1 + self.epsilon_high) & (adv > 0))
               extra["clip_ratio"] = float((clipped.float() * mask).sum() / tokens)
               if cache["ref_logp"] is not None:
                   delta = cache["ref_logp"] - logp.detach()
                   extra["kl"] = float(((torch.exp(delta) - delta - 1) * mask).sum() / tokens)
           return ObjectiveResult((term,), NNEvaluationDataPoint(extra=extra))

       # ---------- checkpointable component ----------

       def _spec(self) -> dict[str, Any]:
           return {
               "objective": "grpo",
               "loss_type": self.loss_type,
               "importance_sampling_level": self.importance_sampling_level,
               "scale_rewards": self.scale_rewards,
               "beta": self.beta,
               "epsilon": self.epsilon,
               "epsilon_high": self.epsilon_high,
               "num_generations": self.num_generations,
               "max_new_tokens": self.max_new_tokens,
               "num_iterations": self.num_iterations,
               "mask_truncated_completions": self.mask_truncated_completions,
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
           return ComponentSpec("rl.grpo", version=1)

       def component_state(self) -> dict[str, Any]:
           return {"spec": self._spec(), "rollouts": self.rollouts}

       def check_component_state(self, state: Mapping[str, Any], *, version: int) -> list[str]:
           problems: list[str] = []
           if set(state) != _STATE_KEYS:
               problems.append(f"the GRPO objective state has keys {sorted(state)}, expected {sorted(_STATE_KEYS)}")
               return problems
           if state["spec"] != self._spec():
               problems.append(
                   f"the checkpoint's GRPO objective {state['spec']!r} does not match this one {self._spec()!r}"
               )
           count = state["rollouts"]
           if isinstance(count, bool) or not isinstance(count, int) or count < 0:
               problems.append(f"malformed GRPO rollout counter {count!r}")
           return problems

       def load_component_state(self, state: Mapping[str, Any], *, version: int) -> None:
           self.rollouts = int(state["rollouts"])
           self._cache = None


   def grpo_objective(
       reward_fn: Callable[[Any, Any], torch.Tensor],
       ref_model: Optional[NNModel] = None,
       *,
       num_generations: int = 8,
       max_new_tokens: int = 256,
       loss_type: str = "dapo",
       importance_sampling_level: str = "token",
       scale_rewards: str = "group",
       beta: float = 0.0,
       epsilon: float = 0.2,
       epsilon_high: Optional[float] = None,
       num_iterations: int = 1,
       mask_truncated_completions: bool = False,
       temperature: float = 1.0,
       top_k: Optional[int] = None,
       top_p: Optional[float] = None,
       stop_token_ids: Sequence[int] = (),
       seed: int = 0,
       nonfinite: str = "fail",
   ) -> GRPOObjective:
       """GRPO, DAPO, Dr. GRPO, GSPO and CISPO as an objective, with TRL 1.19's names and normalizations."""
       return GRPOObjective(
           reward_fn,
           ref_model,
           num_generations=num_generations,
           max_new_tokens=max_new_tokens,
           loss_type=loss_type,
           importance_sampling_level=importance_sampling_level,
           scale_rewards=scale_rewards,
           beta=beta,
           epsilon=epsilon,
           epsilon_high=epsilon_high,
           num_iterations=num_iterations,
           mask_truncated_completions=mask_truncated_completions,
           temperature=temperature,
           top_k=top_k,
           top_p=top_p,
           stop_token_ids=stop_token_ids,
           seed=seed,
           nonfinite=nonfinite,
       )
   ```

   Notes on the code, so the worker does not change them:
   - `_completion_logits` packs each row as `[valid prompt | valid completion | padding]` with a stable sort of the padding flags, so one causal forward scores every row and padding never precedes a real token. The logit at packed position `prompt_len + j − 1` predicts completion token `j`. FEAT-187 imports `_completion_logits` and `_prompts_of`. It returns logits, not FEAT-180's `response_logprobs(..., per_token=True)`: that helper gives log-probabilities at temperature 1 of the given tokens only, while GRPO needs them at `logits / temperature` and FEAT-187's `gkd` mode needs the whole vocabulary.
   - The rollout seed is `(seed · 1_000_003 + rollouts) % 2**63`, so a resumed run (which restores `rollouts`) draws the same samples as an uninterrupted one.
   - `num_iterations > 1` keeps one rollout in `self._cache` and refuses a different prompt batch before the rollout is used up. This replaces TRL's `RepeatSampler`: the user's loader repeats each batch.
   - The reward function receives `(samples, ctx.batch)`, so a batch tuple can carry answers or other per-prompt data after the prompt ids.
   - `check_run` raises `TypeError` for a model without `sample()` before `freeze_reference` runs, so a plain `NNModel` is refused before anything is frozen.
   - `__call__` refuses `extra_metrics` passed to `train()` with a `ValueError`, before anything is sampled or updated. The record has no labels to score, so the metrics would never be called. This is the rule #875 set for `kd_objective` at `alpha=1` (commit 5dcd2fe7, PR #1174), which follows the ranking task's refusal.
   - The objective's own state is its spec and the rollout counter. The reference is `FrozenModel(ref_model, name="grpo.reference", save="once")` in `__nnx_components__`, so its weights are written once per run and each checkpoint holds only their digest. On resume the component registry, not this objective, handles the reference: FEAT-185 restores changed reference weights from the run file and refuses a resume it cannot restore, or one with a reference added or removed.

3. **Exports.**
   - `src/nnx/paradigms/__init__.py`: add `from .rl import GRPOObjective, grpo_objective` after `from .offline_distillation import (...)` and add `"grpo_objective", "GRPOObjective",` to `__all__` right after `"dpo_train_step_factory",`. In the module docstring's public-surface list, after the `dpo_train_step_factory` bullet, add:

     ```text
       - :func:`grpo_objective` / :class:`GRPOObjective` — GRPO, DAPO,
         Dr. GRPO, GSPO and CISPO as an objective: rollouts from
         :meth:`GenerativeNNModel.sample`, group-relative advantages and
         TRL 1.19's loss normalizations.
     ```

   - `src/nnx/__init__.py`: in the `from .paradigms import (...)` block (L207-L224) add `GRPOObjective,` before `JEPAObjective,` and `grpo_objective,` after `feature_kd_train_step_factory,` (ruff's isort order). In `__all__`, after `"dpo_train_step_factory",` (L553) add:

     ```python
         # On-policy RL (GRPO family)
         "grpo_objective",
         "GRPOObjective",
     ```

   - `tests/test_public_api_exports.py` asserts only the names it lists, so it needs no change; the new `test_grpo_api_is_public` covers the exports.

4. **API catalog.** In `scripts/docs/api_reference_catalog.txt`, after the §14.6 DPO block (it ends with `@api nnx.paradigms.dpo.dpo_train_step_factory`, L1035) and before `## 15. Embeddings`, add:

   ```text
   ### 14.7. On-policy RL (GRPO family)

   Walkthrough at [Language modeling §8](lm.md#8-on-policy-rl-grpo-and-its-variants).

   @api nnx.paradigms.rl members=

   @api nnx.paradigms.rl.grpo_objective

   @api nnx.paradigms.rl.GRPOObjective

   @api nnx.paradigms.rl.group_advantages

   @api nnx.paradigms.rl.grpo_token_loss

   @api nnx.paradigms.rl.grpo_loss_term
   ```

   Then run `uv run python -m scripts.docs.build_api_reference`.

5. **Docs.** In `docs/lm.md`:
   - In §7 "Integrations built on the LM path", after the `dpo_train_step_factory` bullet (L489), add:

     ```text
         - `grpo_objective` on-policy RL: GRPO, DAPO, Dr. GRPO, GSPO and CISPO (see [§8](#8-on-policy-rl-grpo-and-its-variants)).
     ```

   - Replace the last bullet of §7 (L499-L500):

     ```text
     - Production-scale RLHF / PPO (DPO is the lightweight preference path
       NNx ships; full PPO is intentionally out of scope).
     ```

     with:

     ```text
     - Production-scale RLHF: PPO with a learned value model, and rollouts
       generated by a separate inference server or across machines. NNx ships
       DPO for preferences and `grpo_objective` (§8) for on-policy RL with
       rollouts sampled in the training process.
     ```

   - Append a new last section:

     ````markdown
     ## 8. On-policy RL: GRPO and its variants

     `grpo_objective(reward_fn, ref_model=None, ...)` trains a `GenerativeNNModel` with Group Relative Policy Optimization (GRPO) and the variants of TRL 1.19's `GRPOTrainer`, under the same option names. Pass it as `objective=` to `NNModel.train` or `Trainer.train`. Each training batch is a `(B, P)` tensor of prompt ids (all prompts in a batch have one length), or a tuple whose first item is one. For every batch the objective:

     1. samples `num_generations` completions per prompt with `GenerativeNNModel.sample` (§4.8);
     2. calls `reward_fn(samples, batch)`, which returns one float per completion: a `(B * num_generations,)` tensor, in `samples`' row order (prompt 0's completions first);
     3. turns rewards into advantages: each reward minus its prompt group's mean, divided by the group's standard deviation plus `1e-4` (`scale_rewards="group"`), by the batch's (`"batch"`), or not divided (`"none"`);
     4. returns the clipped policy-gradient loss as loss terms, so the shared update engine runs backward, gradient accumulation, mixed precision, clipping and the optimizer step.

     ```python
     import torch
     from nnx import NNOptimParams, NNTrainParams, grpo_objective

     policy = ...     # a GenerativeNNModel after supervised fine-tuning
     reference = ...  # a second GenerativeNNModel with the same weights (needed only when beta > 0)


     def reward(samples, batch):
         # samples.completion_ids is (N, C); samples.completion_mask is True up to and including the stop id.
         return (samples.completion_ids[:, 0] == 7).float()  # one float per completion


     objective = grpo_objective(reward, reference, num_generations=8, max_new_tokens=32, loss_type="grpo", beta=0.04)
     prompts = [(torch.randint(8, 16, (4, 3)),) for _ in range(20)]  # 20 batches of 4 prompts, 3 tokens each
     policy.train(
         params=NNTrainParams(n_epochs=1, train_loader=prompts, optim=NNOptimParams.builder().adamw(max_lr=1e-5).build()),
         objective=objective,
     )
     ```

     | Method | Arguments |
     |---|---|
     | DAPO (the default) | `loss_type="dapo"`, usually with `epsilon_high=0.28`: token losses summed and divided by the update window's token count |
     | GRPO | `loss_type="grpo"`: each completion's mean token loss, averaged over completions |
     | Dr. GRPO | `loss_type="dr_grpo"`, usually with `scale_rewards="none"`: divided by completions × `max_new_tokens` |
     | GSPO | `loss_type="grpo"`, `importance_sampling_level="sequence"`, `epsilon=3e-4`, `epsilon_high=4e-4`: one importance weight per completion |
     | CISPO | `loss_type="cispo"`: the importance weight is capped at `epsilon_high` (default 5.0) and detached, so clipped tokens still train |

     Other options:

     - `beta > 0` with `ref_model` adds the per-token KL penalty `exp(ℓ_ref − ℓ) − (ℓ_ref − ℓ) − 1` against the frozen reference. The reference is frozen when training starts and stored once per run, not in every checkpoint. A reference that is the policy's net, lies inside it or shares a parameter with it is refused.
     - `num_iterations=μ` reuses each rollout for μ optimizer updates. The loader must yield each prompt batch μ times in a row (`[batch for batch in batches for _ in range(μ)]`), and `accumulate_grad_batches` must be 1.
     - `mask_truncated_completions=True` gives no loss to completions that reached `max_new_tokens` without a stop id.
     - `temperature`, `top_k`, `top_p`, `stop_token_ids` and `seed` are passed to `sample`. Rollout `k` uses the seed `seed * 1_000_003 + k`, so a resumed run samples what an uninterrupted one would.

     Each step's record (`NNEvaluationDataPoint.extra`) holds `reward`, `reward_std`, `frac_reward_zero_std` (the share of groups whose rewards are all equal, which teach nothing), `completion_length`, `clip_ratio` and, with a reference, `kl`.

     Scope: rollouts are sampled in the training process, one batch at a time, by the model being trained. There is no separate inference server, no asynchronous or off-policy rollout queue, no value model (PPO), no dynamic sampling and no overlong shaping option (write length penalties into `reward_fn`).
     ````

6. **CHANGELOG.** Under `## [Unreleased]` → `### Added`:

   ```text
   - **`grpo_objective`: on-policy RL for language models.** `grpo_objective(reward_fn, ref_model=None, *, num_generations=8, max_new_tokens=256, loss_type="dapo", importance_sampling_level="token", scale_rewards="group", beta=0.0, epsilon=0.2, epsilon_high=None, num_iterations=1, mask_truncated_completions=False, ...)` samples a group of completions per prompt with `GenerativeNNModel.sample`, scores them with `reward_fn` and trains with GRPO, DAPO, Dr. GRPO, GSPO (`importance_sampling_level="sequence"`) or CISPO, using TRL 1.19's names and loss normalizations. An optional frozen reference adds a KL penalty and is stored once per run.
   ```

7. **Tests.** New file `tests/test_paradigms_rl.py`. It lifts the study's reference core verbatim from `code/post_a/02_grpo_variants.py` L92-L125 (renamed `ref_group_advantages`, `ref_policy_loss`) and checks every variant against it, then trains end to end through `NNModel.train`:

   ```python
   """Tests for nnx.paradigms.rl: the GRPO family as an objective (FEAT-186)."""

   from __future__ import annotations

   import contextlib
   import io

   import pytest
   import torch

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
   from nnx.objectives import LossTerm
   from nnx.paradigms.rl import group_advantages, grpo_loss_term, grpo_objective, grpo_token_loss


   # ---- reference core, verbatim from the roadmap study's code/post_a/02_grpo_variants.py L92-L125 ----
   def ref_group_advantages(rewards, group_size, scale="group", estimator="grpo", eps=1e-4):
       r = rewards.view(-1, group_size)
       if estimator == "rloo":
           adv = r - (r.sum(1, keepdim=True) - r) / (group_size - 1)
       else:
           adv = r - r.mean(1, keepdim=True)
           if scale == "group":
               adv = adv / (r.std(1, keepdim=True) + eps)
           elif scale == "batch":
               adv = adv / (r.std() + eps)
       return adv.reshape(-1)


   def ref_policy_loss(
       logp,
       old_logp,
       adv,
       mask,
       *,
       variant="dapo",
       eps_low=0.2,
       eps_high=0.28,
       cispo_max=5.0,
       ref_logp=None,
       kl_beta=0.0,
       max_len=None,
   ):
       A = adv.unsqueeze(1)
       log_ratio = logp - old_logp
       if variant == "gspo":
           seq = (log_ratio * mask).sum(1) / mask.sum(1).clamp(min=1)
           log_ratio = (logp - logp.detach() + seq.detach().unsqueeze(1)).clamp(max=10.0)
       ratio = torch.exp(log_ratio)
       if variant == "cispo":
           per_tok = -ratio.clamp(max=cispo_max).detach() * A * logp
       else:
           per_tok = -torch.min(ratio * A, ratio.clamp(1 - eps_low, 1 + eps_high) * A)
       if kl_beta > 0:
           d = ref_logp - logp
           per_tok = per_tok + kl_beta * (torch.exp(d) - d - 1)
       m = mask.float()
       if variant in ("grpo", "gspo"):
           return ((per_tok * m).sum(1) / m.sum(1).clamp(min=1)).mean()
       if variant == "dr_grpo":
           return (per_tok * m).sum() / (m.size(0) * max_len)
       return (per_tok * m).sum() / m.sum().clamp(min=1)


   def _window_value(terms: list[LossTerm]) -> torch.Tensor:
       return sum(t.numerator for t in terms) / sum(t.denominator for t in terms)


   def _tensors(seed=0, rows=12, steps=5):
       g = torch.Generator().manual_seed(seed)
       logp = (-torch.rand(rows, steps, generator=g) * 3).requires_grad_()
       old = logp.detach() + 0.3 * torch.randn(rows, steps, generator=g)  # a second use of the rollout: ratio != 1
       ref = logp.detach() + 0.2 * torch.randn(rows, steps, generator=g)
       lengths = torch.randint(1, steps + 1, (rows,), generator=g)
       mask = (torch.arange(steps) < lengths[:, None]).float()
       rewards = torch.randint(0, 2, (rows,), generator=g).float()
       return logp, old, ref, mask, rewards


   VARIANTS = {  # loss_type, importance_sampling_level, epsilon, epsilon_high, beta -> the core's variant
       "grpo": ("grpo", "token", 0.2, 0.2, 0.04, dict(variant="grpo", eps_low=0.2, eps_high=0.2, kl_beta=0.04)),
       "dapo": ("dapo", "token", 0.2, 0.28, 0.0, dict(variant="dapo", eps_low=0.2, eps_high=0.28)),
       "dr_grpo": ("dr_grpo", "token", 0.2, 0.2, 0.0, dict(variant="dr_grpo", eps_low=0.2, eps_high=0.2)),
       "gspo": ("grpo", "sequence", 3e-4, 4e-4, 0.0, dict(variant="gspo", eps_low=3e-4, eps_high=4e-4)),
       "cispo": ("cispo", "token", 0.2, 5.0, 0.0, dict(variant="cispo", cispo_max=5.0)),
   }


   @pytest.mark.parametrize("name", list(VARIANTS))
   @pytest.mark.parametrize("scale", ["group", "batch", "none"])
   def test_loss_and_gradient_match_the_reference_core(name, scale):
       loss_type, level, eps, eps_high, beta, core = VARIANTS[name]
       logp, old, ref, mask, rewards = _tensors()
       adv = group_advantages(rewards, 4, scale)
       assert torch.equal(adv, ref_group_advantages(rewards, 4, scale))
       per_token, _ = grpo_token_loss(
           logp,
           old,
           adv,
           mask,
           loss_type=loss_type,
           importance_sampling_level=level,
           epsilon_low=eps,
           epsilon_high=eps_high,
           beta=beta,
           ref_logp=ref,
       )
       ours = _window_value([grpo_loss_term(per_token, mask, loss_type=loss_type, max_new_tokens=5)])
       (g_ours,) = torch.autograd.grad(ours, logp)
       theirs = ref_policy_loss(logp, old, adv, mask, ref_logp=ref, max_len=5, **core)
       (g_theirs,) = torch.autograd.grad(theirs, logp)
       assert abs(float(ours.detach()) - float(theirs.detach())) <= 1e-6
       assert torch.allclose(g_ours, g_theirs, atol=1e-7)


   @pytest.mark.parametrize("loss_type", ["grpo", "dapo", "dr_grpo", "cispo"])
   def test_two_microbatches_give_the_full_batch_loss(loss_type):
       """The window value over two halves equals TRL's loss on the whole batch
       (dapo / cispo: tokens of the window; grpo, dr_grpo: equal halves)."""
       logp, old, _, mask, rewards = _tensors(rows=8)
       adv = group_advantages(rewards, 4, "group")
       kw = dict(
           loss_type=loss_type,
           importance_sampling_level="token",
           epsilon_low=0.2,
           epsilon_high=0.28 if loss_type != "cispo" else 5.0,
           beta=0.0,
           ref_logp=None,
       )
       full, _ = grpo_token_loss(logp, old, adv, mask, **kw)
       whole = _window_value([grpo_loss_term(full, mask, loss_type=loss_type, max_new_tokens=5)])
       halves = []
       for s in (slice(0, 4), slice(4, 8)):
           part, _ = grpo_token_loss(logp[s], old[s], adv[s], mask[s], **kw)
           halves.append(grpo_loss_term(part, mask[s], loss_type=loss_type, max_new_tokens=5))
       assert torch.allclose(_window_value(halves), whole, atol=1e-7)


   def test_group_advantages_on_the_studys_example():
       rewards = torch.tensor([0.0, 1.0, 0.0, 0.0])
       assert torch.allclose(group_advantages(rewards, 4, "none"), torch.tensor([-0.25, 0.75, -0.25, -0.25]))
       assert torch.allclose(group_advantages(rewards, 4, "group"), torch.tensor([-0.5, 1.5, -0.5, -0.5]), atol=5e-4)


   def test_grpo_api_is_public():
       import nnx

       assert nnx.grpo_objective is grpo_objective and nnx.paradigms.GRPOObjective is nnx.GRPOObjective
       assert {"grpo_objective", "GRPOObjective"} <= set(nnx.__all__) & set(nnx.paradigms.__all__)


   # ---------------- end to end through NNModel.train ----------------

   TARGETS = torch.tensor([4, 5, 6, 7])


   def _policy(seed=0):
       set_seed(seed)
       tp = NNTransformerParams(
           input_dim=16,
           output_dim=16,
           vocab_size=16,
           n_layers=1,
           d_model=16,
           n_heads=2,
           max_seq_len=16,
           hidden_dims=None,
           dropout_prob=0.0,
       )
       return GenerativeNNModel(net_params=tp, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY))


   def _reward(samples, batch):
       return torch.isin(samples.completion_ids[:, 0], TARGETS).float()


   def _train(policy, objective, batches, *, epochs=1, accumulate=1, salt="rl"):
       with contextlib.redirect_stdout(io.StringIO()):
           return policy.train(
               params=NNTrainParams(
                   n_epochs=epochs,
                   seed=0,
                   overwrite_existing=True,
                   train_loader=batches,
                   optim=NNOptimParams.builder().adamw(max_lr=1e-2).grad_clip(1.0).accumulate_grad(accumulate).build(),
               ),
               objective=objective,
               salt=salt,
           )


   def _batches(n=20, b=4, seed=1):
       g = torch.Generator().manual_seed(seed)
       return [(torch.randint(8, 16, (b, 3), generator=g),) for _ in range(n)]


   @pytest.mark.parametrize("loss_type", ["grpo", "dapo", "dr_grpo", "cispo"])
   def test_grpo_objective_raises_the_reward(loss_type, tmp_path, monkeypatch):
       monkeypatch.chdir(tmp_path)
       policy = _policy()
       objective = grpo_objective(_reward, num_generations=8, max_new_tokens=2, loss_type=loss_type)
       run = _train(policy, objective, _batches(), epochs=2, salt=loss_type)
       rewards = [i.train_edp.extra["reward"] for i in run.idps if i.train_edp is not None]
       assert objective.rollouts == 40
       first, last = sum(rewards[:5]) / 5, sum(rewards[-5:]) / 5
       assert last > first + 0.2, (first, last)


   def test_kl_penalty_uses_the_frozen_reference(tmp_path, monkeypatch):
       monkeypatch.chdir(tmp_path)
       policy, ref = _policy(), _policy()
       objective = grpo_objective(_reward, ref, num_generations=4, max_new_tokens=2, loss_type="grpo", beta=0.04)
       before = {k: v.clone() for k, v in ref.net.state_dict().items()}
       run = _train(policy, objective, _batches(n=4))
       assert all(torch.equal(v, before[k]) for k, v in ref.net.state_dict().items())
       assert not any(p.requires_grad for p in ref.net.parameters())
       kls = [i.train_edp.extra["kl"] for i in run.idps if i.train_edp is not None]
       assert kls[0] == pytest.approx(0.0, abs=1e-6) and kls[-1] > 0
       state = objective.component_state()
       assert set(state) == {"spec", "rollouts"} and state["rollouts"] == 4 and state["spec"]["beta"] == 0.04
       (frozen,) = objective.__nnx_components__
       assert frozen.name == "grpo.reference" and frozen.save == "once"
       assert (tmp_path / "runs" / run.id / "components" / "grpo.reference.pt").is_file()  # once per run


   def test_num_iterations_reuses_each_rollout(tmp_path, monkeypatch):
       monkeypatch.chdir(tmp_path)
       batches = _batches(n=3)
       objective = grpo_objective(_reward, num_generations=4, max_new_tokens=2, num_iterations=2)
       run = _train(_policy(), objective, [b for b in batches for _ in range(2)])
       assert objective.rollouts == 3
       clips = [i.train_edp.extra["clip_ratio"] for i in run.idps if i.train_edp is not None]
       assert clips[0] == 0.0  # the first use of a rollout is on-policy: ratio 1
       with pytest.raises(RuntimeError, match=r"num_iterations=2\): use 2 of a rollout got another prompt batch"):
           _train(
               _policy(),
               grpo_objective(_reward, num_generations=4, max_new_tokens=2, num_iterations=2),
               batches,
               salt="bad",
           )
       with pytest.raises(ValueError, match=r"num_iterations=2\) needs accumulate_grad_batches=1, got 2"):
           _train(
               _policy(),
               grpo_objective(_reward, num_generations=4, max_new_tokens=2, num_iterations=2),
               batches,
               accumulate=2,
               salt="acc",
           )


   def test_mask_truncated_completions_drops_unfinished_rows(tmp_path, monkeypatch):
       monkeypatch.chdir(tmp_path)
       objective = grpo_objective(
           _reward, num_generations=4, max_new_tokens=2, stop_token_ids=[99], mask_truncated_completions=True
       )
       run = _train(_policy(), objective, _batches(n=2))  # no completion can stop: every row is masked
       assert all(i.train_edp is None or i.train_edp.loss is None for i in run.idps)


   @pytest.mark.parametrize(
       ("kwargs", "error", "message"),
       [
           (dict(num_generations=1), ValueError, "num_generations must be at least 2"),
           (dict(loss_type="gspo"), ValueError, "GSPO is loss_type='grpo' with importance_sampling_level='sequence'"),
           (dict(loss_type="dapo", importance_sampling_level="sequence"), ValueError, "needs loss_type='grpo'"),
           (dict(scale_rewards=True), ValueError, "scale_rewards must be 'group', 'batch' or 'none'"),
           (dict(beta=0.1), ValueError, "beta=0.1 needs ref_model"),
           (dict(epsilon=1.0), ValueError, "epsilon"),
           (dict(mask_truncated_completions=1), ValueError, "mask_truncated_completions must be True or False"),
       ],
   )
   def test_bad_options_are_refused_at_construction(kwargs, error, message):
       with pytest.raises(error, match=message):
           grpo_objective(_reward, **kwargs)


   def test_spec_names_every_rollout_and_loss_setting():
       objective = grpo_objective(_reward, num_generations=4, max_new_tokens=2, loss_type="dr_grpo")
       assert objective.spec() == objective._spec()
       assert objective.spec()["loss_type"] == "dr_grpo" and objective.spec()["num_generations"] == 4
       assert grpo_objective(_reward, loss_type="grpo").spec() != grpo_objective(_reward, loss_type="dapo").spec()


   def test_epsilon_high_defaults():
       assert grpo_objective(_reward).epsilon_high == 0.2
       assert grpo_objective(_reward, loss_type="cispo").epsilon_high == 5.0
       assert grpo_objective(_reward, epsilon_high=0.28).epsilon_high == 0.28


   def test_reward_fn_must_return_one_finite_reward_per_completion(tmp_path, monkeypatch):
       monkeypatch.chdir(tmp_path)
       bad = grpo_objective(lambda s, b: torch.zeros(3), num_generations=4, max_new_tokens=2)
       with pytest.raises(
           ValueError, match=r"reward_fn must return a \(16,\) tensor, one reward per completion, got shape \(3,\)"
       ):
           _train(_policy(), bad, _batches(n=1))
       nan = grpo_objective(lambda s, b: torch.full((16,), float("nan")), num_generations=4, max_new_tokens=2)
       with pytest.raises(ValueError, match="NaN or infinite rewards"):
           _train(_policy(), nan, _batches(n=1), salt="nan")


   def test_reference_inside_the_policy_is_refused(tmp_path, monkeypatch):
       monkeypatch.chdir(tmp_path)
       policy = _policy()
       objective = grpo_objective(_reward, policy, num_generations=4, max_new_tokens=2, beta=0.1)
       with pytest.raises(ValueError, match="the reference model must not be part of model.net"):
           _train(policy, objective, _batches(n=1))


   def test_extra_metrics_are_refused_before_any_update(tmp_path, monkeypatch):
       monkeypatch.chdir(tmp_path)
       policy = _policy()
       before = {key: value.clone() for key, value in policy.net.state_dict().items()}
       params = NNTrainParams(
           n_epochs=1,
           seed=0,
           overwrite_existing=True,
           train_loader=_batches(n=1),
           optim=NNOptimParams.builder().adamw(max_lr=1e-2).build(),
           extra_metrics={"x": lambda y, p: 0.0},
       )
       objective = grpo_objective(_reward, num_generations=4, max_new_tokens=2)
       with contextlib.redirect_stdout(io.StringIO()), pytest.raises(ValueError, match="drop extra_metrics"):
           policy.train(params=params, objective=objective, salt="metrics")
       assert all(torch.equal(value, before[key]) for key, value in policy.net.state_dict().items())
   ```

   What the end-to-end tests rely on: a 1-layer `TransformerNN` with a 16-token vocabulary; prompts of 3 tokens drawn from ids 8-15; the reward is 1.0 when the first completion token is in `{4, 5, 6, 7}` (a random policy scores about 0.25). With a stand-in batched sampler the recorded reward rose from 0.312 (mean of the first 5 steps) to 0.981 (last 5) for each of grpo, dapo, dr_grpo and cispo. The test asserts only `last > first + 0.2`, so it does not depend on the exact sampling stream of FEAT-166.

**Run id.** FIX-161 (same batch, P1) makes an objective's class name and its public `spec()` part of the run id. This objective's `spec()` returns `_spec()`, so two runs that differ in any rollout or loss setting get different run ids. If FIX-161 has not merged yet, `spec()` is simply not read by the run id, and no `state()` field is added either way. On resume, `check_component_state` still compares the saved `spec` with the live one.

**Torch floor (2.4).** The code uses `torch.sort(..., stable=True)`, `Tensor.gather`, `torch.logsumexp`, `torch.clamp`, `torch.isin` (tests) and `torch.std`, all present at torch 2.4.

**Size.** About 470 lines of module code, 310 of tests and 90 of docs, catalog and exports: L, one PR. The parts depend on each other (the tests import the module; the docs describe its options), so the PR is not split.

**Worker setup.** Branch from `develop` after FEAT-166 and FEAT-185 have merged. `uv sync --frozen --all-extras` installs torch and every extra the tests need.

## Acceptance criteria

- [ ] `tests/test_paradigms_rl.py` is written first and fails on `develop` (`ModuleNotFoundError: nnx.paradigms.rl`). Check: `uv run pytest tests/test_paradigms_rl.py`
- [ ] `spec()` returns the objective's rollout and loss settings (`_spec()`), which FIX-161 records in the run id. Check: `uv run pytest tests/test_paradigms_rl.py::test_spec_names_every_rollout_and_loss_setting`
- [ ] For grpo, dapo, dr_grpo, gspo and cispo under each of `scale_rewards` "group", "batch" and "none", the loss equals the study's reference core within 1e-6 and its gradient within 1e-7, with `ℓ_old ≠ ℓ` (a reused rollout). Check: `uv run pytest tests/test_paradigms_rl.py::test_loss_and_gradient_match_the_reference_core`
- [ ] Two microbatches give the full-batch loss for each loss type, and the advantages of the study's example group are `[-0.25, 0.75, -0.25, -0.25]` ("none") and `[-0.5, 1.5, -0.5, -0.5]` ("group"). Check: `uv run pytest tests/test_paradigms_rl.py::test_two_microbatches_give_the_full_batch_loss tests/test_paradigms_rl.py::test_group_advantages_on_the_studys_example`
- [ ] Trained through `NNModel.train`, each of grpo, dapo, dr_grpo and cispo raises the mean reward of the last 5 steps by more than 0.2 over the first 5, after 40 rollouts. Check: `uv run pytest tests/test_paradigms_rl.py::test_grpo_objective_raises_the_reward`
- [ ] With `beta=0.04` the reference stays unchanged and frozen, the first recorded `kl` is 0 within 1e-6, the objective's own state holds only its spec and 4 rollouts, and the reference's weights are written once, to `runs/<run_id>/components/grpo.reference.pt`. Check: `uv run pytest tests/test_paradigms_rl.py::test_kl_penalty_uses_the_frozen_reference`
- [ ] `num_iterations=2` samples once per two batches, records `clip_ratio` 0.0 on the first use, and refuses another prompt batch mid-rollout and `accumulate_grad_batches=2`. Check: `uv run pytest tests/test_paradigms_rl.py::test_num_iterations_reuses_each_rollout`
- [ ] `mask_truncated_completions=True` with an unreachable stop id masks every row (every recorded loss is `None`). Check: `uv run pytest tests/test_paradigms_rl.py::test_mask_truncated_completions_drops_unfinished_rows`
- [ ] Bad options, a wrong-shaped or non-finite reward, a reference inside the policy, and `extra_metrics` are refused with the messages in step 2. Check: `uv run pytest tests/test_paradigms_rl.py -k "refused or epsilon_high_defaults or reward_fn_must_return"`
- [ ] `grpo_objective` and `GRPOObjective` are exported from `nnx` and `nnx.paradigms`. Check: `uv run pytest tests/test_paradigms_rl.py::test_grpo_api_is_public`
- [ ] The existing paradigm and objective tests pass. Check: `uv run pytest tests/test_objective_engine.py tests/test_objective_resume.py tests/test_paradigms_distillation.py tests/test_public_api_exports.py`
- [ ] The catalog has §14.7 and `docs/api.md` is regenerated. Check: `grep -c "^### 14.7. On-policy RL (GRPO family)$" scripts/docs/api_reference_catalog.txt` prints `1`
- [ ] `docs/lm.md` has §8 and the new §7 scope bullet. Check: `grep -c "^## 8. On-policy RL: GRPO and its variants$" docs/lm.md` prints `1` and `grep -c "full PPO is intentionally out of scope" docs/lm.md` prints `0`
- [ ] The CHANGELOG entry exists under `### Added`. Check: `grep -c "on-policy RL for language models" CHANGELOG.md` prints `1`
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] The docs build is clean. Check: `uv run python -m scripts.docs.build_docs --check`

## Evidence

| Location | What it shows |
|---|---|
| [lm.md L475-L500](https://github.com/thekaveh/NNx/blob/747ac31/docs/lm.md#L475-L500) | §7 "Scope explicit": RLHF / PPO out of scope; DPO is the only preference path. |
| [objectives.py L81-L150](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/objectives.py#L81-L150) | `LossTerm`: numerator, denominator, window normalisation. |
| [objectives.py L155-L240](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/objectives.py#L155-L240) | `ObjectiveContext`, `ObjectiveResult`, `Objective.check_run`, `check_accumulation`. |
| [objectives.py L348-L465](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/objectives.py#L348-L465) | `KDObjective`: the frozen-second-model pattern this objective follows. |
| [objectives.py L468-L483](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/objectives.py#L468-L483) | `_own_precision` for the frozen reference. |
| [_step_helpers.py L121-L132](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_step_helpers.py#L121-L132) | `pinned_eval`. |
| [_step_helpers.py L168-L188](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/_step_helpers.py#L168-L188) | `freeze_apart`, which FEAT-185's `freeze_reference` calls, and its refusal messages. |
| [components.py L130-L144](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/components.py#L130-L144) | The `StatefulComponent` protocol and optional `check_component_state`. |
| [nn_model.py L5545-L5547](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L5545-L5547) | `ComponentRegistry.discover` registers the objective as a component. |
| [paradigms/__init__.py](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/paradigms/__init__.py) | The paradigm exports and docstring. |
| [nnx/__init__.py L207-L224](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/__init__.py#L207-L224) | The top-level paradigms import block. |
| [api_reference_catalog.txt L1031-L1035](https://github.com/thekaveh/NNx/blob/747ac31/scripts/docs/api_reference_catalog.txt#L1031-L1035) | §14.6 DPO, after which §14.7 goes. |
| [01_grpo.out L5-L13](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/01_grpo.out#L5-L13) | The study's GRPO on NNx: 0.315 → 0.892, parity 0.0, 8 reference copies, 61.7 vs 11.7 ms per step. |
| [02_grpo_variants.out L5-L15](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/02_grpo_variants.out#L5-L15) | Five variants: parity ≤ 1.0e-08, val p_correct 0.814-0.886, the example advantages, 108 lines of user code. |
| [02_grpo_variants.py L92-L125](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/02_grpo_variants.py#L92-L125) | The reference core the parity test lifts. |
| [01_grpo.py](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/code/post_a/01_grpo.py) | The study's hand-written GRPO objective on NNx. |
| [nnx_mapping_posttraining_a.md L23-L140](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md#L23-L140) | PA Q1 (GRPO) and Q2 (variants). |
| [nnx_mapping_posttraining_a.md L719-L740](https://github.com/thekaveh/NNx/blob/173f95b/research_notes/NNx%20research%20and%20ecosystem%20roadmap/nnx_mapping_posttraining_a.md#L719-L740) | P-RL R1, the proposal this ticket implements. |

## Scope

**In:** `nnx.paradigms.rl` with `grpo_objective`, `GRPOObjective` and the pure helpers `group_advantages`, `grpo_token_loss`, `grpo_loss_term`; loss types grpo, dapo, dr_grpo and cispo, GSPO through `importance_sampling_level="sequence"`; `scale_rewards`; the k3 KL penalty against a frozen reference held by `FrozenModel`; `num_iterations` rollout reuse; `mask_truncated_completions`; the component state; exports, catalog §14.7, `docs/lm.md` §7-§8, CHANGELOG and tests.

**Out:**
- `GenerativeNNModel.sample` and `SampleBatch`: FEAT-166.
- `FrozenModel` and `freeze_reference`: FEAT-185.
- On-policy distillation (`onpolicy_distill_objective`): FEAT-187.
- DAPO's dynamic sampling (drop or re-sample groups whose rewards are all equal) and overlong reward shaping: no ticket. TRL 1.19 has neither as a trainer option; overlong shaping is a reward helper there (`trl.rewards.get_soft_overlong_punishment`), which a user can call inside `reward_fn`.
- TRL 1.19's other loss types (`bnpo`, `luspo`, `sapo`, `vespo`), its two-sided `delta` clip, `use_bias_correction_kl`, the off-policy mask and the RLOO advantage estimator: no ticket.
- A `RepeatSampler` data helper for `num_iterations > 1`: no ticket (the docs give the one-line loader).
- Prompt batches of different lengths: no ticket. `sample` takes a 2-D tensor of one length per batch here; FEAT-166 accepts ragged lists, but the objective reads tensors.
- Multiple reward functions with weights, vLLM or remote rollouts, PPO with a value model: no ticket (FIX-173 records remote rollouts as not planned).

## Dependencies

**Blocked by:** FEAT-166 (`GenerativeNNModel.sample` → `SampleBatch`), FEAT-185 (`FrozenModel`, `freeze_reference`).

**Blocks:** FEAT-187.

**Related:** #996 (DEC-020), FIX-161 (records `spec()` in the run id).

Assumes FEAT-166 provides what its ticket states: `sample` accepts a 2-D `torch.long` tensor of prompts as `prompts_ids`, is keyword-callable with `num_generations`, `max_new_tokens`, `temperature`, `top_k`, `top_p`, `stop_token_ids` (a list, possibly empty) and `seed`, runs under `torch.no_grad()` and restores the net's modes, and returns a `SampleBatch` on the model's device whose rows are in `repeat_interleave` order, with bool `prompt_mask` / `completion_mask` (True up to and including the stop id) and bool `finished`.

Assumes FEAT-185 provides `FrozenModel(model, *, name, save="once")` and `freeze_reference(model, *, policy=None)` in the new module `src/nnx/reference_models.py` (also exported from the top-level `nnx` package), with `FrozenModel` implementing the component protocol, with `name` and `save` readable as attributes, and that the component registry registers the components an object lists in `__nnx_components__`, then writes a `save="once"` component's weights to `runs/<run_id>/components/<name>.pt` once per run. `GRPOObjective` lists its reference there under the name `grpo.reference`, and calls `freeze_reference(self.ref_model, policy=model)` in `check_run`, where the policy is first known.
