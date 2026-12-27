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

from .._causal import require_causal_net
from .._step_helpers import pinned_eval
from .._validation import require_count, require_finite_real, shown
from ..components import ComponentSpec
from ..nn.params.nn_evaluation_data_point import NNEvaluationDataPoint
from ..objectives import LossTerm, Objective, ObjectiveContext, ObjectiveResult, _own_precision
from ..reference_models import FrozenModel, freeze_reference

if TYPE_CHECKING:
    from ..nn.generative_nn_model import GenerativeNNModel
    from ..nn.nn_model import NNModel

__all__ = ["GRPOObjective", "grpo_loss_term", "grpo_objective", "grpo_token_loss", "group_advantages"]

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
    """``(N, C)`` log-probabilities of each completion token at ``logits /
    temperature``, and 0 at the padding: a net that bans its pad id gives
    ``-inf`` there, which the loss's mask would turn into NaN."""
    picked = _completion_logits(forward, samples, output) / temperature
    targets = samples.completion_ids.to(picked.device).unsqueeze(-1)
    logps = picked.gather(-1, targets).squeeze(-1) - picked.logsumexp(dim=-1)
    return logps.masked_fill(~samples.completion_mask.to(picked.device).bool(), 0.0)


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
        # "batch" divides by the std of the whole microbatch's rewards, so the engine refuses accumulation (FIX-201).
        self.batch_coupled = scale_rewards == "batch"
        self.mask_truncated_completions = mask_truncated_completions
        self.rollouts = 0
        # The reference is a checkpointed component of its own, its weights stored once per run;
        # the component registry registers what an object lists in __nnx_components__ (FEAT-185 (#1233)).
        self.__nnx_components__: tuple[Any, ...] = ()
        if ref_model is not None:
            self.__nnx_components__ = (FrozenModel(ref_model, name="grpo.reference", save="once"),)
        self._cache: Optional[dict[str, Any]] = None

    # ---------- run checks ----------

    def check_run(
        self, model: NNModel, *, optimizers: Mapping[str, torch.optim.Optimizer], callbacks: Sequence[Any]
    ) -> None:
        """Refuse a model that cannot sample, a reference whose net is
        bidirectional (``NNTransformerParams(causal=False)``), and a
        reference that is the policy's net, lies inside it or shares a
        parameter with it; then freeze the reference. A new run starts its
        rollouts afresh, whatever an earlier run of this instance sampled;
        a stateful resume then restores the saved counter."""
        if not callable(getattr(model, "sample", None)):
            raise TypeError(
                f"grpo_objective trains a GenerativeNNModel, which samples completions with sample(), got "
                f"{type(model).__name__}"
            )
        if self.ref_model is not None:
            require_causal_net(self.ref_model, owner="grpo_objective", role="the reference model")
            freeze_reference(self.ref_model, policy=model)
        self.rollouts = 0
        self._cache = None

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
        # Until torch 2.11 autocast caches the weights a no_grad forward cast, without their gradient:
        # drop those of the rollout (and of a reward_fn that runs the policy), or they would not train.
        torch.clear_autocast_cache()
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
        """The rollout and loss settings: part of the run id (FIX-161 (#1180))."""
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
